package commands

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/state"
)

type ncclFabricPolicy struct {
	ring bool
}

func ncclPolicyForClass(class string) ncclFabricPolicy {
	return ncclFabricPolicy{ring: class == "cycle"}
}

func ncclPolicyForLedger(ledger *state.Ledger, host string) ncclFabricPolicy {
	layout, _ := ledger.Get("fabric_layout")
	if fabric.ManagementFabric(layout) {
		roster, _ := ledger.Get("roster")
		if entries, err := fabric.ParseRoster(roster); err == nil {
			if topology, ok := recordedDirectTopology(ledger, entries); ok {
				class, _ := topology.Classify(host)
				return ncclPolicyForClass(class)
			}
		}
	}
	return ncclFabricPolicy{}
}

func (p ncclFabricPolicy) assignments() []nccl.EnvAssignment {
	if !p.ring {
		return nil
	}
	return []nccl.EnvAssignment{
		{Name: "NCCL_ALGO", Value: "Ring"},
		{Name: "NCCL_RUNTIME_CONNECT", Value: "1"},
		{Name: "NCCL_CUMEM_ENABLE", Value: "1"},
	}
}

func (p ncclFabricPolicy) algorithm(saved string, out io.Writer) string {
	if !p.ring {
		return saved
	}
	const required = "Ring"
	if saved != "" && saved != required && out != nil {
		_, _ = fmt.Fprintln(out, "Warning: ignoring the saved NCCL algorithm on a fabric that requires Ring.")
	}
	return required
}

func (p ncclFabricPolicy) validateEnvironment() error {
	for _, required := range p.assignments() {
		if value := os.Getenv(required.Name); value != "" && value != required.Value {
			return fmt.Errorf("ring NCCL requires %s; remove the conflicting override", required)
		}
	}
	return nil
}

func (p ncclFabricPolicy) servingEnvironment(opts []string) ([]string, error) {
	if !p.ring {
		return opts, nil
	}
	if err := p.validateEnvironment(); err != nil {
		return nil, err
	}
	if err := validateServingProbeEnvironment(opts); err != nil {
		return nil, err
	}
	for i := 0; i < len(opts); i++ {
		flag, value, inline := strings.Cut(opts[i], "=")
		switch flag {
		case "--env-file":
			return nil, fmt.Errorf("ring NCCL requires explicit Docker environment values; omit --env-file")
		case "-e", "--env":
			if !inline {
				i++
				value = opts[i]
			}
		default:
			value = opts[i][2:]
		}
		name, val, literal := strings.Cut(value, "=")
		if !literal {
			val = os.Getenv(name)
		}
		for _, required := range p.assignments() {
			if name == required.Name && val != required.Value {
				return nil, fmt.Errorf("ring NCCL requires %s; remove the conflicting serving override", required)
			}
		}
	}
	for _, required := range p.assignments() {
		opts = append(opts, "-e", required.String())
	}
	return opts, nil
}

func validateRingServingEnvironment(h serveHost, opts string, out io.Writer) error {
	if _, err := h.cycle.policy.servingEnvironment(serving.SplitExtraEnv(opts)); err != nil {
		return err
	}
	h.cycle.policy.algorithm(stateValue(h.home, "nccl_algo"), out)
	return nil
}
