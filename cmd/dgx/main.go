// Command dgx is the unified CLI for DGX Spark cluster setup. It mirrors
// the original shell script spark-pair-setup.sh (and the spark-mac
// companion) in dispatch structure and output; the command packages below
// implement its behavior in Go. The binary still reports the original
// tool's version string until the invoked name is decided separately.
package main

import (
	"os"

	"github.com/beardedeagle/dgx/internal/cli"
	"github.com/beardedeagle/dgx/internal/commands"
)

func main() {
	if code, handled := commands.RunPrivilegedCommand(os.Args[1:], os.Stdout, os.Stderr); handled {
		os.Exit(code)
	}
	os.Exit(cli.Run(os.Args[1:], os.Stdout, os.Stderr))
}
