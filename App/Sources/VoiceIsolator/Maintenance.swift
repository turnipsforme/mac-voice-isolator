import AppKit
import Foundation

/// The virtual mic driver: the copy inside this app versus the one installed in the system.
enum DriverManager {
    static let installedURL = URL(fileURLWithPath: "/Library/Audio/Plug-Ins/HAL/VoiceIsolator.driver")
    static var bundledURL: URL? { Bundle.main.url(forResource: "VoiceIsolator", withExtension: "driver") }

    static var installedVersion: String? { version(installedURL) }
    static var bundledVersion: String? { bundledURL.flatMap(version) }

    private static func version(_ url: URL) -> String? {
        // Read the plist directly: Bundle caches, and the driver changes under us.
        let plist = NSDictionary(contentsOf: url.appendingPathComponent("Contents/Info.plist"))
        return plist?["CFBundleShortVersionString"] as? String
    }

    /// Installs (or updates) the bundled driver. macOS asks for an admin password.
    static func install() async throws {
        guard let driver = bundledURL else { throw MaintenanceError("This app has no driver inside.") }
        try await runAsAdmin("install", driver.path)
    }

    /// Removes the driver only; the app and the voice sample stay.
    static func uninstall() async throws {
        try await runAsAdmin("uninstall", "")
    }

    /// Runs the bundled driver.sh as root. Paths go in as arguments, never into the script text.
    private static func runAsAdmin(_ action: String, _ driverPath: String) async throws {
        guard let script = Bundle.main.url(forResource: "driver", withExtension: "sh") else {
            throw MaintenanceError("driver.sh is missing from the app.")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = [
            "-e", "on run argv",
            "-e", "do shell script (quoted form of item 1 of argv) & \" \" & item 2 of argv & \" \" & (quoted form of item 3 of argv) with administrator privileges",
            "-e", "end run",
            script.path, action, driverPath,
        ]
        let errors = Pipe()
        process.standardError = errors
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            process.terminationHandler = { p in
                if p.terminationStatus == 0 {
                    done.resume()
                } else {
                    let text = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                    // osascript error -128: the user pressed Cancel.
                    done.resume(throwing: MaintenanceError(text.contains("-128") ? "Cancelled." : text))
                }
            }
            do { try process.run() } catch { done.resume(throwing: error) }
        }
    }
}

/// Checks GitHub for a newer release of the app.
enum UpdateChecker {
    static let repo = "turnipsforme/mac-voice-isolator"
    static var currentVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
    }

    struct Release: Decodable {
        let tag_name: String
        let html_url: URL
        var version: String { tag_name.hasPrefix("v") ? String(tag_name.dropFirst()) : tag_name }
    }

    /// The latest release when it is newer than this app, else nil.
    static func newerRelease() async throws -> Release? {
        var request = URLRequest(url: URL(string: "https://api.github.com/repos/\(repo)/releases/latest")!)
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.timeoutInterval = 15
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw MaintenanceError("GitHub didn't answer. Try again later.")
        }
        let release = try JSONDecoder().decode(Release.self, from: data)
        return release.version.compare(currentVersion, options: .numeric) == .orderedDescending ? release : nil
    }
}

struct MaintenanceError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message.trimmingCharacters(in: .whitespacesAndNewlines) }
}
