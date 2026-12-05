package cli

import _ "embed"

// helpText is embedded so the DGX binary can print help on its own.
//
//go:embed help.txt
var helpText string

// Usage returns DGX's help text, including its trailing newline.
func Usage() string { return helpText }
