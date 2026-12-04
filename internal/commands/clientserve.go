package commands

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/tx"
)

// ClientServe implements _client-serve: the Mac client's provisional
// deployment entry point (oracle client_serve). It validates the readiness
// token and the unarmed-transaction guard, runs the requested engine's up
// command (vllm or sglang), prints "SPARK-READY <token>", then reads one
// decision line from stdin: "accept <token>" commits through the dispatch
// tail, "restore <token>" rolls back, prints "SPARK-RESTORED <token>" and
// exits 0 on success, and anything else rolls back into the recovery log
// and exits 1.
//
// SIGHUP (dropped SSH) rolls back into the log file and exits 1, keeping
// the log writable after stdin/stdout are gone.
//
// Args: args are the arguments after _client-serve (token, engine,
// model/flags); stdin carries the coordinator's decision line.
//
// Returns: 0 on accept (or successful restore), 1 otherwise.
func ClientServe(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	done := make(chan struct{})
	defer close(done)
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGHUP)
	defer signal.Stop(sigCh)
	go func() {
		select {
		case <-sigCh:
			signal.Stop(sigCh)
			if held := tx.HeldTx(); held != nil {
				if held.LogFile != "" {
					f, err := os.OpenFile(held.LogFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
					if err == nil {
						_ = held.Rollback(held.LogFile, f)
						_ = f.Close()
					} else {
						_ = held.Rollback(held.LogFile, stderr)
					}
				} else {
					_ = held.Rollback(held.LogFile, stderr)
				}
				held.Release()
			}
			os.Exit(1)
		case <-done:
			return
		}
	}()
	if len(args) == 0 {
		return requireFail(stderr, "invalid client transaction")
	}
	token := args[0]
	if err := serving.ValidateClientToken(token); err != nil || os.Getenv("SPARK_RUN_ID") != "" {
		return requireFail(stderr, "invalid client transaction")
	}
	var engine string
	var rest []string
	if len(args) > 1 {
		engine = args[1]
		rest = args[2:]
	}
	var code int
	switch engine {
	case "vllm":
		code = VLLMUp(rest, stdout, stderr)
	case "sglang":
		code = SGLangUp(rest, stdout, stderr)
	default:
		return requireFail(stderr, "unknown serving engine")
	}
	if code != 0 {
		return code
	}
	_, _ = fmt.Fprintf(stdout, "SPARK-READY %s\n", token)
	decision := ""
	if stdin != nil {
		line, _ := bufio.NewReader(stdin).ReadString('\n')
		decision = strings.TrimRight(line, "\r\n")
	}
	switch decision {
	case "accept " + token:
		return 0
	case "restore " + token:
		if held := tx.HeldTx(); held != nil {
			if err := held.Rollback(held.LogFile, stderr); err != nil {
				return 1
			}
			_, _ = fmt.Fprintf(stdout, "SPARK-RESTORED %s\n", token)
			held.Release()
		} else {
			_, _ = fmt.Fprintf(stdout, "SPARK-RESTORED %s\n", token)
		}
		return 0
	default:
		if held := tx.HeldTx(); held != nil {
			_ = held.Rollback(held.LogFile, stderr)
			held.Release()
		}
		return 1
	}
}
