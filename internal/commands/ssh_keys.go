package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/tx"
)

var publicKeyShape = regexp.MustCompile(`^(ssh-|ecdsa-|sk-)`)

// validatePublicKey mirrors validate_public_key: single line, no CR/LF,
// ssh-/ecdsa-/sk- prefix, and `ssh-keygen -l -f` parses on a temp file.
// The key is treated as data; the temp file is removed.
func validatePublicKey(r runner, key string) error {
	if key == "" || strings.Contains(key, "\n") || strings.Contains(key, "\r") {
		return fmt.Errorf("commands: validate public key: invalid key line")
	}
	if !publicKeyShape.MatchString(key) {
		return fmt.Errorf("commands: validate public key: invalid key line")
	}
	tmp, err := os.CreateTemp("", "dgx-key-*")
	if err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	name := tmp.Name()
	defer func() { _ = os.Remove(name) }()
	if _, err := tmp.WriteString(key + "\n"); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	_, _, code, err := r.localRun("ssh-keygen", []string{"-l", "-f", name}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	if code != 0 {
		return fmt.Errorf("commands: validate public key: rejected")
	}
	return nil
}

// authorizedKeyAppend returns the new authorized_keys bytes with key
// appended when absent, mirroring grant_local's python present check
// (exact line match) and newline handling.
func authorizedKeyAppend(old []byte, key string) []byte {
	keyLine := strings.TrimRight(key, "\n")
	for _, line := range strings.Split(string(old), "\n") {
		if line == keyLine {
			return old
		}
	}
	out := append([]byte(nil), old...)
	if len(out) > 0 && out[len(out)-1] != '\n' {
		out = append(out, '\n')
	}
	out = append(out, keyLine...)
	out = append(out, '\n')
	return out
}

// Shared paths, resolved per call (HOME is test-seamable).
func sharedKeyPath() string { return filepath.Join(os.Getenv("HOME"), ".ssh", "id_ed25519_shared") }

func authorizedKeysPath() string {
	return filepath.Join(os.Getenv("HOME"), ".ssh", "authorized_keys")
}

func sshDirPath() string { return filepath.Join(os.Getenv("HOME"), ".ssh") }

// GrantLocal implements _grant-local: add the stdin key line to this
// node's authorized_keys under the transaction.
func GrantLocal(stdin io.Reader, stdout, stderr io.Writer) int {
	return grantLocal(realRunner{}, stdin, stdout, stderr)
}

func grantLocal(r runner, stdin io.Reader, stdout, stderr io.Writer) int {
	raw, err := io.ReadAll(stdin)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// The oracle reads `key=$(cat)`: command substitution strips trailing
	// newlines; validate_public_key then rejects embedded newlines.
	key := strings.TrimRight(string(raw), "\n")
	if err := validatePublicKey(r, key); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, sshDirPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, authorizedKeysPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return grantLocalWrite(r, key, stderr)
}

// grantLocalWrite performs the directory and file mutations after the
// snapshots are journaled: mkdir 700, append the key when absent, mode
// 600. It is split out so tests can assert the journal-before-write order.
func grantLocalWrite(r runner, key string, stderr io.Writer) int {
	if _, _, code, err := r.localRun("mkdir", []string{"-p", sshDirPath()}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: grant: mkdir .ssh")
		return 1
	}
	if _, _, code, err := r.localRun("chmod", []string{"700", sshDirPath()}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: grant: chmod .ssh")
		return 1
	}
	var old []byte
	si, err := r.statPath(authorizedKeysPath(), false)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if si.kind == "file" {
		old, err = r.readPath(authorizedKeysPath(), false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	next := authorizedKeyAppend(old, key)
	if !bytes.Equal(next, old) {
		if err := r.writeTarget(authorizedKeysPath(), next, 0o600, false); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	} else {
		// Present already: the oracle still chmods to 600 (it's the
		// python's trailing p.chmod), so mirror that.
		if _, _, code, err := r.localRun("chmod", []string{"600", authorizedKeysPath()}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: grant: chmod authorized_keys")
			return 1
		}
	}
	return 0
}

// grantPeerNames lists the grant/purge fleet peers from /etc/hosts.
var grantPeerNames = func() []string {
	hostname, _ := os.Hostname()
	direct := fabricLayout() == "direct" || registeredExistingCycle(os.Getenv("HOME"), hostname)
	return peerNames(hostsFile(), hostname, direct)
}

// grantPeerPrepare stages the peer recovery entry point (peer_prepare).
// Tests substitute a fake; the default stages the running binary and runs
// _prepare-peer on it (see peertransport.go).
var grantPeerPrepare = func(target string) error {
	tr := tx.HeldTx()
	if tr == nil {
		return fmt.Errorf("commands: peer prepare %s: no transaction", target)
	}
	dgxPath, err := peerPrepareReal(realRunner{}, tr, target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")))
	if err != nil {
		return err
	}
	peerStaged[target] = dgxPath
	return nil
}

// grantPeerRun runs one _grant-local on a peer with the key on stdin.
// Tests substitute a fake.
var grantPeerRun = func(target, key string) error {
	tr := tx.HeldTx()
	if tr == nil {
		return fmt.Errorf("commands: peer run %s: no transaction", target)
	}
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return fmt.Errorf("commands: peer run %s: not prepared", target)
	}
	code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")),
		strings.NewReader(key+"\n"), io.Discard, nil, dgxPath, "_grant-local")
	if err != nil || code != 0 {
		return fmt.Errorf("commands: peer run %s: _grant-local (exit %d): %w", target, code, err)
	}
	return nil
}

// Grant implements grant: validate the key, arm, add it locally, then on
// every peer. Args: args are [key] (exactly one).
func Grant(args []string, stdout, stderr io.Writer) int {
	return grant(realRunner{}, args, stdout, stderr)
}

func grant(r runner, args []string, stdout, stderr io.Writer) int {
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	key := ""
	if len(args) > 0 {
		key = args[0]
	}
	if err := validatePublicKey(r, key); err != nil {
		return requireFail(stderr, "grant requires one valid public key line.")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_ = tr
	if _, err := snapshotDirAware(r, tr, sshDirPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, authorizedKeysPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if code := grantLocalWrite(r, key, stderr); code != 0 {
		return code
	}
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
	w.Printf("  key added on %s\n", hostname)
	hosts := hostsFile()
	direct := fabricLayout() == "direct" || registeredExistingCycle(os.Getenv("HOME"), hostname)
	for _, peer := range grantPeerNames() {
		if peer == "" {
			continue
		}
		target := clusterTransferHost(peer, hosts, direct)
		if err := grantPeerPrepare(target); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := grantPeerRun(target, key); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("  key added on %s\n", peer)
	}
	return 0
}

// revokeSharedKey removes the shared key's lines from authorized_keys,
// mirroring the oracle's SPARK_REVOKE regex exactly: one optional options
// field (quoted spaces belong to it), then (ssh-|ecdsa-|sk-)\S+ blob, and
// removal when the key pair matches OR the trailing comment is exactly
// shared-cluster-key.
func revokeSharedKey(auth []byte, pub string) []byte {
	keyType, keyBlob := revokeKeyParts(pub)
	var out []byte
	for _, line := range strings.SplitAfter(string(auth), "\n") {
		if isRevokeLine(line, keyType, keyBlob) {
			continue
		}
		out = append(out, line...)
	}
	return out
}

// revokeKeyParts extracts (type, blob) from the public key (first two
// whitespace-separated fields).
func revokeKeyParts(pub string) (string, string) {
	fields := strings.Fields(pub)
	if len(fields) >= 2 {
		return fields[0], fields[1]
	}
	return "", ""
}

// isRevokeLine reports whether one authorized_keys line must be removed.
func isRevokeLine(line, keyType, keyBlob string) bool {
	stripped := strings.TrimLeft(line, " \t")
	if stripped == "" || strings.HasPrefix(stripped, "#") {
		return false
	}
	mType, mBlob, rest, ok := matchAuthorizedKey(stripped)
	if !ok {
		return false
	}
	if mType == keyType && mBlob == keyBlob {
		return true
	}
	if strings.TrimSpace(rest) == "shared-cluster-key" {
		return true
	}
	return false
}

// matchAuthorizedKey parses one line like the oracle regex: optional
// options field, then type + blob. Quoted sections keep spaces inside the
// options field.
func matchAuthorizedKey(stripped string) (keyType, keyBlob, rest string, ok bool) {
	// Skip an optional options field: the oracle allows one field of
	// quoted/escaped words before the type.
	pos := 0
	// Try with options: parse one options field, then expect type/blob.
	if fields, end, err := parseOptionsField(stripped); err == nil && end > 0 {
		tail := strings.TrimLeft(stripped[end:], " \t")
		if kt, kb, r, ok2 := parseTypeBlob(tail); ok2 {
			return kt, kb, r, true
		}
		_ = fields
	}
	kt, kb, r, ok2 := parseTypeBlob(stripped)
	if ok2 {
		return kt, kb, r, true
	}
	_ = pos
	return "", "", "", false
}

// parseOptionsField returns the span of the leading options field.
func parseOptionsField(s string) (string, int, error) {
	// Optional single options field: sequence of quoted or non-space
	// words ending at the first unquoted space followed by a type.
	i := 0
	for i < len(s) {
		c := s[i]
		if c == '\\' {
			i += 2
			continue
		}
		if c == '"' {
			i++
			for i < len(s) && s[i] != '"' {
				if s[i] == '\\' {
					i++
				}
				i++
			}
			if i >= len(s) {
				return "", 0, fmt.Errorf("unterminated quote")
			}
			i++
			continue
		}
		if c == ' ' || c == '\t' {
			// End of the candidate options field.
			return s[:i], i, nil
		}
		i++
	}
	return "", 0, fmt.Errorf("no options field")
}

// parseTypeBlob parses "(ssh-|ecdsa-|sk-)\S+ blob" at the start of s.
func parseTypeBlob(s string) (string, string, string, bool) {
	// The type is the first whitespace-separated token.
	sp := strings.IndexAny(s, " \t")
	if sp < 0 {
		return "", "", "", false
	}
	typ := s[:sp]
	if !publicKeyShape.MatchString(typ) {
		return "", "", "", false
	}
	rest := strings.TrimLeft(s[sp:], " \t")
	sp2 := strings.IndexAny(rest, " \t")
	var blob, tail string
	if sp2 < 0 {
		blob, tail = rest, ""
	} else {
		blob, tail = rest[:sp2], rest[sp2:]
	}
	if blob == "" {
		return "", "", "", false
	}
	return typ, blob, tail, true
}
