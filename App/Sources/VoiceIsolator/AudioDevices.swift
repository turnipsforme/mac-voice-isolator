import AppKit
import CoreAudio
import Foundation

/// UID of the virtual microphone published by the Voice Isolator driver.
let virtualDeviceUID = "VoiceIsolatorDevice_UID"

struct AudioDevice: Identifiable, Hashable {
    let id: AudioDeviceID
    let uid: String
    let name: String
    let inputChannels: Int
    let outputChannels: Int

    var isVirtualMic: Bool { uid == virtualDeviceUID }
}

enum AudioDevices {
    static func all() -> [AudioDevice] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr
        else { return [] }

        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids) == noErr
        else { return [] }

        return ids.compactMap { id in
            guard let uid = stringProperty(id, kAudioDevicePropertyDeviceUID) else { return nil }
            let name = stringProperty(id, kAudioObjectPropertyName) ?? uid
            return AudioDevice(
                id: id, uid: uid, name: name,
                inputChannels: channelCount(id, scope: kAudioObjectPropertyScopeInput),
                outputChannels: channelCount(id, scope: kAudioObjectPropertyScopeOutput))
        }
    }

    /// Real microphones the app can listen to (never its own virtual device).
    static func inputs() -> [AudioDevice] {
        all().filter { $0.inputChannels > 0 && !$0.isVirtualMic }
    }

    static func virtualMic() -> AudioDevice? {
        all().first { $0.isVirtualMic }
    }

    static func defaultInputID() -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var id = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let err = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &id)
        return err == noErr && id != 0 ? id : nil
    }

    /// The mic to capture from. `uid` empty means "follow the system default".
    /// When the system default is our own virtual mic, uses `whenDefaultIsVirtual`,
    /// then another input, so the app never records its own output.
    static func resolveInput(uid: String, whenDefaultIsVirtual: String = "") -> AudioDevice? {
        let inputs = inputs()
        if !uid.isEmpty, let match = inputs.first(where: { $0.uid == uid }) {
            return match
        }
        if !whenDefaultIsVirtual.isEmpty, let def = defaultInputID(), def == virtualMic()?.id,
           let match = inputs.first(where: { $0.uid == whenDefaultIsVirtual }) {
            return match
        }
        if let def = defaultInputID(), let match = inputs.first(where: { $0.id == def }) {
            return match
        }
        // Prefer the built-in microphone, then anything else.
        return inputs.first(where: { $0.name.localizedCaseInsensitiveContains("MacBook") })
            ?? inputs.first
    }

    static func stringProperty(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let err = withUnsafeMutablePointer(to: &value) { ptr in
            AudioObjectGetPropertyData(id, &address, 0, nil, &size, ptr)
        }
        guard err == noErr, let value else { return nil }
        return value.takeRetainedValue() as String
    }

    private static func channelCount(_ id: AudioObjectID, scope: AudioObjectPropertyScope) -> Int {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr, size > 0 else {
            return 0
        }
        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, raw) == noErr else { return 0 }
        let list = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        return list.reduce(0) { $0 + Int($1.mNumberChannels) }
    }
}

/// Calls `onChange` on the main queue when devices are added or removed or the
/// default input changes.
final class AudioDeviceWatcher {
    private let onChange: () -> Void
    private var addresses: [AudioObjectPropertyAddress] = [
        AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain),
        AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain),
    ]
    private var block: AudioObjectPropertyListenerBlock?

    init(onChange: @escaping () -> Void) {
        self.onChange = onChange
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.onChange()
        }
        self.block = block
        for i in addresses.indices {
            AudioObjectAddPropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &addresses[i], DispatchQueue.main, block)
        }
    }

    deinit {
        guard let block else { return }
        for i in addresses.indices {
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &addresses[i], DispatchQueue.main, block)
        }
    }
}

// MARK: - Who is using the virtual mic

/// Custom property published by the driver: how many apps (other than this
/// one) are running I/O on the virtual mic right now.
private var activeUsersAddress = AudioObjectPropertyAddress(
    mSelector: AudioObjectPropertySelector(0x7669_5573), // 'viUs'
    mScope: kAudioObjectPropertyScopeGlobal,
    mElement: kAudioObjectPropertyElementMain)

extension AudioDevices {
    /// Number of call apps listening to the virtual mic, or nil when the
    /// installed driver is too old to report it.
    static func virtualMicUsers(_ device: AudioDeviceID) -> Int? {
        numberProperty(device, activeUsersAddress)
    }

    /// A CFNumber custom property of one of the driver's objects, nil if it has none.
    static func numberProperty(_ object: AudioObjectID, _ address: AudioObjectPropertyAddress) -> Int? {
        var address = address
        let device = object
        guard AudioObjectHasProperty(device, &address) else { return nil }
        var value: Unmanaged<CFPropertyList>?
        var size = UInt32(MemoryLayout<Unmanaged<CFPropertyList>?>.size)
        let err = withUnsafeMutablePointer(to: &value) { ptr in
            AudioObjectGetPropertyData(device, &address, 0, nil, &size, ptr)
        }
        guard err == noErr, let value else { return nil }
        let number = value.takeRetainedValue() as? NSNumber
        return number?.intValue ?? 0
    }
}

/// Calls `onChange` on the main queue when the number of apps listening to the
/// virtual mic changes.
final class VirtualMicUsageWatcher {
    private let device: AudioDeviceID
    private var address = activeUsersAddress
    private var block: AudioObjectPropertyListenerBlock?

    init(device: AudioDeviceID, onChange: @escaping () -> Void) {
        self.device = device
        let block: AudioObjectPropertyListenerBlock = { _, _ in onChange() }
        self.block = block
        AudioObjectAddPropertyListenerBlock(device, &address, DispatchQueue.main, block)
    }

    deinit {
        if let block {
            AudioObjectRemovePropertyListenerBlock(device, &address, DispatchQueue.main, block)
        }
    }
}

// MARK: - Hiding the virtual mic, default input

extension AudioDevices {
    static let driverBundleID = "agency.prompt-digital.VoiceIsolator.Driver"

    /// The driver's plug-in object, present even while the virtual mic is hidden.
    static func driverPlugin() -> AudioObjectID? {
        var bundleID = driverBundleID as CFString
        var plugin = AudioObjectID(kAudioObjectUnknown)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslateBundleIDToPlugIn,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        // The bundle ID goes in as the qualifier; the plug-in's ID comes back as the data.
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let err = withUnsafeMutablePointer(to: &bundleID) { qualifier in
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject), &address,
                UInt32(MemoryLayout<CFString>.size), qualifier, &size, &plugin)
        }
        return err == noErr && plugin != kAudioObjectUnknown ? plugin : nil
    }

    private static let hiddenAddress = AudioObjectPropertyAddress(
        mSelector: AudioObjectPropertySelector(0x7669_4864), // 'viHd'
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)

    /// Whether the installed driver supports hiding (1.2 and later).
    static func canHideVirtualMic() -> Bool {
        guard let plugin = driverPlugin() else { return false }
        var address = hiddenAddress
        return AudioObjectHasProperty(plugin, &address)
    }

    /// Whether the driver has the virtual mic hidden right now (it stays hidden if the app quit).
    static func isVirtualMicHidden() -> Bool {
        driverPlugin().flatMap { numberProperty($0, hiddenAddress) } == 1
    }

    /// Removes the virtual mic from every app's mic list, or brings it back.
    /// Returns false when the installed driver is too old to do it.
    @discardableResult
    static func setVirtualMicHidden(_ hidden: Bool) -> Bool {
        guard let plugin = driverPlugin() else { return false }
        var address = hiddenAddress
        guard AudioObjectHasProperty(plugin, &address) else { return false }
        let number = NSNumber(value: hidden ? 1 : 0)
        var value = Unmanaged<CFPropertyList>.passUnretained(number)
        return AudioObjectSetPropertyData(
            plugin, &address, 0, nil, UInt32(MemoryLayout<Unmanaged<CFPropertyList>>.size), &value) == noErr
    }

    /// Makes `device` the system's default microphone. Apps set to "System default"
    /// (Zoom, Meet in Chrome, FaceTime, ...) follow it.
    @discardableResult
    static func setDefaultInput(_ device: AudioDeviceID) -> Bool {
        var id = device
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        return AudioObjectSetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &address, 0, nil,
            UInt32(MemoryLayout<AudioDeviceID>.size), &id) == noErr
    }

    /// Whether some process is doing I/O on the device right now.
    static func isRunningSomewhere(_ device: AudioDeviceID) -> Bool {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var running: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(device, &address, 0, nil, &size, &running) == noErr && running != 0
    }
}

// MARK: - Which apps are using a microphone

/// An app (not this one) that is recording from a microphone.
struct MicUser: Hashable {
    let bundleID: String
    let name: String
    /// True when it records from the Voice Isolator Microphone.
    let usesVirtualMic: Bool
}

extension AudioDevices {
    /// Apps recording from any microphone right now. Needs macOS 14; empty before.
    /// Helper processes (Chrome Helper, ...) are reported as their app.
    static func micUsers(virtualMic: AudioDeviceID?) -> [MicUser] {
        guard #available(macOS 14, *) else { return [] }
        let me = getpid()
        var users: [String: MicUser] = [:]
        for process in objectList(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyProcessObjectList) {
            var running: UInt32 = 0
            var pid: pid_t = 0
            guard scalar(process, kAudioProcessPropertyIsRunningInput, &running), running != 0,
                  scalar(process, kAudioProcessPropertyPID, &pid), pid != me,
                  let app = owningApp(pid: pid, bundleID: stringProperty(process, kAudioProcessPropertyBundleID))
            else { continue }
            let devices = objectList(process, kAudioProcessPropertyDevices, scope: kAudioObjectPropertyScopeInput)
            // Unknown device lists (empty) count as ours, so the app never nags by mistake.
            // One app can have several recording processes; any on a real mic counts.
            let onlyVirtual = devices.allSatisfy { $0 == virtualMic }
            let previous = users[app.bundleID]
            users[app.bundleID] = MicUser(
                bundleID: app.bundleID, name: app.name,
                usesVirtualMic: onlyVirtual && (previous?.usesVirtualMic ?? true))
        }
        return Array(users.values)
    }

    /// FaceTime and phone calls record from a system daemon, not the app.
    private static let daemonApps = ["com.apple.avconferenced": "com.apple.FaceTime"]

    /// The outermost .app that `pid` belongs to; nil for plain daemons.
    private static func owningApp(pid: pid_t, bundleID: String?) -> (bundleID: String, name: String)? {
        if let bundleID, let appID = daemonApps[bundleID],
           let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: appID) {
            return (appID, FileManager.default.displayName(atPath: url.path).replacingOccurrences(of: ".app", with: ""))
        }
        guard let url = NSRunningApplication(processIdentifier: pid)?.bundleURL ?? executableURL(pid) else { return nil }
        let parts = url.pathComponents
        guard let i = parts.firstIndex(where: { $0.hasSuffix(".app") }) else { return nil }
        let appURL = URL(fileURLWithPath: NSString.path(withComponents: Array(parts[...i])))
        guard let bundle = Bundle(url: appURL), let id = bundle.bundleIdentifier else { return nil }
        let name = (bundle.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (bundle.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? appURL.deletingPathExtension().lastPathComponent
        return (id, name)
    }

    private static func executableURL(_ pid: pid_t) -> URL? {
        var buffer = [CChar](repeating: 0, count: Int(MAXPATHLEN) * 4)
        guard proc_pidpath(pid, &buffer, UInt32(buffer.count)) > 0 else { return nil }
        return URL(fileURLWithPath: String(cString: buffer))
    }

    private static func objectList(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
                                   scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> [AudioObjectID] {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(object, &address, 0, nil, &size) == noErr, size > 0 else { return [] }
        var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(object, &address, 0, nil, &size, &ids) == noErr else { return [] }
        return Array(ids.prefix(Int(size) / MemoryLayout<AudioObjectID>.size))
    }

    private static func scalar<T: FixedWidthInteger>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ value: inout T) -> Bool {
        var address = AudioObjectPropertyAddress(
            mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size = UInt32(MemoryLayout<T>.size)
        return AudioObjectGetPropertyData(object, &address, 0, nil, &size, &value) == noErr
    }
}
