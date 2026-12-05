package commands

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/tx"
)

// refuseNonTerminalRuns refuses when any decision-* run is non-terminal.
func refuseNonTerminalRuns(logDir, current string) error {
	if current == "" {
		if held := tx.HeldTx(); held != nil {
			current = held.RunID
		}
	}
	entries, err := os.ReadDir(logDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, "decision-") {
			continue
		}
		run := strings.TrimPrefix(name, "decision-")
		if !ncclBuildIDPattern.MatchString(run) || run == current {
			continue
		}
		path := filepath.Join(logDir, name)
		if !ownedRegular(path) {
			return fmt.Errorf("unsafe NCCL decision record: %s", path)
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		decision := strings.TrimSpace(string(raw))
		_, rolled := os.Stat(filepath.Join(logDir, "run-"+run, "rolled-back"))
		if !CompleteDecision(decision, run, rolled == nil) {
			return fmt.Errorf("NCCL cleanup refused while run %s needs recovery", run)
		}
	}
	return nil
}

// ncclCleanLogNames returns the prune-eligible detail and log keys.
func ncclCleanLogNames(home, logDir, current string) ([]string, error) {
	if current == "" {
		if held := tx.HeldTx(); held != nil {
			current = held.RunID
		}
	}
	var keys []string
	details := filepath.Join(home, ".local/share/spark-pair-nccl/details")
	if err := checkLogDir(details); err != nil {
		return nil, err
	}
	if entries, err := os.ReadDir(details); err == nil {
		for _, e := range entries {
			name := e.Name()
			run, ok := MatchDetailLogName(name)
			if !ok {
				continue
			}
			path := filepath.Join(details, name)
			if !ownedRegular(path) {
				continue
			}
			info, _ := os.Stat(path)
			if info.Mode().Perm() != 0o600 {
				continue
			}
			f, err := os.Open(path)
			if err != nil {
				continue
			}
			buf := make([]byte, 8192)
			n, _ := f.Read(buf)
			_ = f.Close()
			first, _, _ := strings.Cut(string(buf[:n]), "\n")
			if first != "spark-pair-nccl-detail-v1 "+run {
				continue
			}
			if !completeRun(logDir, run, current) {
				continue
			}
			keys = append(keys, "detail/"+name)
		}
	}
	if err := checkLogDir(logDir); err != nil {
		return nil, err
	}
	if entries, err := os.ReadDir(logDir); err == nil {
		for _, e := range entries {
			name := e.Name()
			if !MatchRunLogName(name) {
				continue
			}
			path := filepath.Join(logDir, name)
			if !ownedRegular(path) {
				continue
			}
			info, _ := os.Stat(path)
			if info != nil && info.Mode().Perm()&0o022 != 0 {
				if dinfo, err := os.Stat(logDir); err == nil && dinfo.Mode().Perm()&0o077 != 0 {
					continue
				}
			}
			f, err := os.Open(path)
			if err != nil {
				continue
			}
			buf := make([]byte, 16384)
			n, _ := f.Read(buf)
			_ = f.Close()
			text := string(buf[:n])
			lines := strings.Split(text, "\n")
			if len(lines) < 2 || lines[0] != "Logging to "+path {
				continue
			}
			marker := strings.TrimSpace(lines[1])
			if strings.HasPrefix(marker, "spark-pair-nccl-run-v1 ") {
				run := strings.TrimPrefix(marker, "spark-pair-nccl-run-v1 ")
				if !ncclBuildIDPattern.MatchString(run) {
					continue
				}
				if !completeRun(logDir, run, current) {
					continue
				}
				keys = append(keys, "log/"+name)
				continue
			}
			// Legacy logs without a marker need a recognized tail.
			raw, err := os.ReadFile(path)
			if err != nil {
				continue
			}
			start := 0
			if len(raw) > 8192 {
				start = len(raw) - 8192
			}
			tail := string(raw[start:])
			tl := strings.Split(strings.TrimSuffix(tail, "\n"), "\n")
			if len(tl) == 0 {
				continue
			}
			last := tl[len(tl)-1]
			if last == "Rollback complete. Recorded restoration steps succeeded. Log: "+path ||
				strings.HasPrefix(last, "Skipping validation (--no-test). Run it later:") ||
				strings.HasPrefix(last, "NCCL tuning complete:") ||
				strings.HasPrefix(last, "NCCL validation complete:") ||
				strings.HasPrefix(last, "  Warning: measured bandwidth is below 15 GB/s. Inspect the fabric with:") ||
				strings.HasPrefix(last, "Retained: ") ||
				strings.HasPrefix(last, "Baseline retained: gain <=3%;") ||
				last == "  Measured bandwidth is at least 15 GB/s." {
				keys = append(keys, "log/"+name)
			}
		}
	}
	return keys, nil
}

// completeRun reports whether run is terminal in logDir.
func completeRun(logDir, run, current string) bool {
	if run == "" || run == current || !ncclBuildIDPattern.MatchString(run) {
		return false
	}
	path := filepath.Join(logDir, "decision-"+run)
	if !ownedRegular(path) {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	decision := strings.TrimSpace(string(raw))
	_, rolled := os.Stat(filepath.Join(logDir, "run-"+run, "rolled-back"))
	return CompleteDecision(decision, run, rolled == nil)
}

// checkLogDir validates an NCCL log directory is owned and not a symlink.
func checkLogDir(dir string) error {
	info, err := os.Lstat(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	resolved, err := filepath.EvalSymlinks(dir)
	st, ok := info.Sys().(*syscall.Stat_t)
	if err != nil || resolved != dir || !info.IsDir() || !ok || st.Uid != uint32(os.Getuid()) {
		return fmt.Errorf("Unsafe NCCL log directory: %s", dir) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// ownedRegular reports whether path is a single-link owned regular file.
func ownedRegular(path string) bool {
	info, err := os.Lstat(path)
	if err != nil {
		return false
	}
	if !info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0 {
		return false
	}
	if stat, ok := info.Sys().(*syscall.Stat_t); ok {
		if stat.Uid != uint32(os.Getuid()) || stat.Nlink != 1 {
			return false
		}
	}
	return true
}
