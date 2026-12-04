package commands

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"strconv"
	"strings"
)

const maxDockerAccessEnvironment = 2 << 20

func dockerInvocation(r runner, args []string) (string, []string, []byte, error) {
	if dockerInGroup(r) {
		return "docker", args, nil, nil
	}
	self, err := os.Executable()
	if err != nil {
		return "", nil, nil, fmt.Errorf("locate Docker access helper: %w", err)
	}
	docker, err := exec.LookPath("docker")
	if err != nil {
		return "", nil, nil, err
	}
	docker, err = filepath.Abs(docker)
	if err != nil {
		return "", nil, nil, err
	}
	environment, err := json.Marshal(os.Environ())
	if err != nil || len(environment) > maxDockerAccessEnvironment {
		return "", nil, nil, fmt.Errorf("could not encode Docker access environment")
	}
	// The executable and command arguments travel directly to sudo. The
	// Docker client environment stays on the child's stdin and is never
	// interpreted by sudo or included in a command trace.
	prefix := binary.BigEndian.AppendUint32(nil, uint32(len(environment)))
	argv := []string{"-u", "#" + strconv.Itoa(os.Getuid()), "-g", "docker", "--", self, "_docker-access", docker}
	return "sudo", append(argv, args...), append(prefix, environment...), nil
}

// DockerAccess executes an approved Docker CLI operation as the same
// unprivileged user with the Docker group. Args contain the Docker path
// and literal arguments. Stdin contains the caller's environment followed
// by the command input. The child receives stdout and stderr unchanged.
func DockerAccess(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	uid := strconv.Itoa(os.Getuid())
	dockerGroup, err := user.LookupGroup("docker")
	if err != nil || os.Geteuid() == 0 || os.Getenv("SUDO_UID") != uid || os.Getuid() != os.Geteuid() ||
		dockerGroup.Gid != strconv.Itoa(os.Getegid()) {
		return requireFail(stderr, "Docker access helper requires the invoking user and Docker group")
	}
	if len(args) < 2 || !filepath.IsAbs(args[0]) || filepath.Clean(args[0]) != args[0] || filepath.Base(args[0]) != "docker" ||
		!allowedDockerAccessCommand(args[1:]) {
		return requireFail(stderr, "invalid Docker access invocation")
	}
	environment, err := readDockerAccessEnvironment(stdin)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	cmd := exec.Command(args[0], args[1:]...)
	cmd.Env, cmd.Stdin, cmd.Stdout, cmd.Stderr = environment, stdin, stdout, stderr
	if err := cmd.Run(); err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return exit.ExitCode()
		}
		return requireFail(stderr, "could not start Docker CLI")
	}
	return 0
}

func allowedDockerAccessCommand(args []string) bool {
	switch args[0] {
	case "build", "cp", "create", "exec", "inspect", "load", "logs", "ps", "pull", "rename", "rm", "run", "save", "start", "stop":
		return true
	case "image":
		return len(args) > 1 && args[1] == "inspect"
	default:
		return false
	}
}

func readDockerAccessEnvironment(stdin io.Reader) ([]string, error) {
	var length uint32
	if err := binary.Read(stdin, binary.BigEndian, &length); err != nil || length == 0 || length > maxDockerAccessEnvironment {
		return nil, fmt.Errorf("invalid Docker access environment length")
	}
	data := make([]byte, length)
	if _, err := io.ReadFull(stdin, data); err != nil {
		return nil, fmt.Errorf("incomplete Docker access environment")
	}
	var environment []string
	if err := json.Unmarshal(data, &environment); err != nil || environment == nil {
		return nil, fmt.Errorf("invalid Docker access environment")
	}
	for _, assignment := range environment {
		name, _, valid := strings.Cut(assignment, "=")
		if !valid || name == "" || strings.ContainsRune(assignment, '\x00') {
			return nil, fmt.Errorf("invalid Docker environment assignment")
		}
	}
	return environment, nil
}
