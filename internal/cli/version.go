package cli

// Version is the current dgx version.
//
// The binary keeps the version the paired shell setup used (0.24.0) so
// the command line is recognizably the same tool.
const Version = "0.24.0"

// VersionLine is the exact output of the original implementation's `version | --version | -v`
// dispatch branch: "dgx <version>".
const VersionLine = "dgx " + Version
