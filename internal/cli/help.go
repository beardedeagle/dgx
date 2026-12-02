package cli

import _ "embed"

// helpText is the usage body the original implementation's `usage()` prints. It is kept
// byte-identical to the comment block of spark-pair-setup.sh; the test suite
// in this package re-derives the text from the reference script when one is
// present and fails if the two drift. It is embedded (not parsed at
// runtime) so the binary is self-contained.
//
//go:embed help.txt
var helpText string

// Usage returns the exact help text the original implementation prints for --help.
//
// Returns the help text as a multi-line string ending in a newline.
func Usage() string { return helpText }
