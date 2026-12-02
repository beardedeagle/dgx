package cli

// Version is the single project version recorded by spark-pair-setup.sh.
// The binary reports it byte-identically until the invoked name is decided
// separately.
const Version = "0.24.0"

// VersionLine is the exact output of the original implementation's `version | --version | -v`
// dispatch branch: "spark-pair-setup <version>".
const VersionLine = "spark-pair-setup " + Version
