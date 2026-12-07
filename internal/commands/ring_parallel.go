package commands

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
)

var ringServingFlags = map[string]string{
	"--tensor-parallel-size": "tp", "--tp-size": "tp", "-tp": "tp",
	"--pipeline-parallel-size": "pp", "--pp-size": "pp", "-pp": "pp",
	"--nnodes": "nnodes", "-n": "nnodes",
	"--node-rank": "node-rank", "-r": "node-rank",
	"--master-addr": "master-addr", "--master-port": "master-port",
	"--dist-init-addr": "dist-init-addr", "--nccl-init-addr": "dist-init-addr",
	"--distributed-executor-backend": "backend", "--headless": "headless",
	"--moe-runner-backend": "moe-runner",
}

var ringUnsupportedFlags = []string{
	"--config", "--use-ray", "--disaggregation-mode", "--all2all-backend", "--moe-a2a-backend",
	"--enable-dp-attention", "--enable-dp-lm-head", "--enable-expert-parallel", "--no-enable-expert-parallel",
	"--enable-elastic-ep", "--no-enable-elastic-ep", "--enable-ep-weight-filter", "--enable-eplb", "--eplb-config",
	"--enable-waterfill",
	"--enable-dp-attention-local-control-broadcast", "--mm-enable-dp-encoder", "--enable-shared-experts-attn-tp",
	"--attn-dp-size", "--moe-dp-size", "--dwdp-size", "--shared-experts-tp-size", "--max-ep-size",
	"--decode-context-parallel-size", "--prefill-context-parallel-size", "--attention-context-parallel-size",
	"--dcp-size", "--attn-cp-size", "--enable-prefill-cp", "-dcp", "-pcp",
}

var ringUnsupportedFlagPrefixes = []string{
	"--data-parallel-", "--dp-", "--attention-data-parallel-", "--moe-data-parallel-",
	"--expert-parallel-", "--ep-", "--elastic-ep-", "--eplb-", "-dp", "-ep",
}

func validateRingParallel(argv []string, order []string, topology fabric.DirectTopology) error {
	var start int
	vllm := len(argv) >= 4 && slices.Equal(argv[:3], []string{"native", "vllm", "serve"})
	switch {
	case vllm:
		start = 4
	case len(argv) >= 6 && slices.Equal(argv[:5], []string{"native", "python3", "-m", "sglang.launch_server", "--model-path"}):
		start = 6
	default:
		return fmt.Errorf("ring serving requires native vLLM or SGLang arguments")
	}
	if model := argv[start-1]; strings.HasPrefix(model, "-") || strings.HasPrefix(model, "@") {
		return fmt.Errorf("ring serving requires a model argument before launch options")
	}
	flags := argv[start:]
	values := make(map[string]string)
	var tp, pp int
	for i := 0; i < len(flags); i++ {
		flag, value, inline := strings.Cut(flags[i], "=")
		if flag == "--" || strings.HasPrefix(flag, "@") {
			return fmt.Errorf("ring serving requires explicit parallel arguments on the command line")
		}
		if !strings.HasPrefix(flag, "-") || flag == "-" {
			continue
		}
		flag = strings.ReplaceAll(flag, "_", "-")
		field := ringServingFlags[flag]
		if field == "" {
			if err := rejectUnverifiedRingFlag(flag); err != nil {
				return err
			}
			continue
		}
		switch flag {
		case "--tp-size", "--pp-size", "--dist-init-addr", "--nccl-init-addr":
			if vllm {
				return fmt.Errorf("unsupported vLLM ring option %s", flag)
			}
		case "-tp", "-pp", "-n", "-r", "--master-addr", "--master-port", "--distributed-executor-backend", "--headless":
			if !vllm {
				return fmt.Errorf("unsupported SGLang ring option %s", flag)
			}
		}
		if _, exists := values[field]; exists && field != "tp" && field != "pp" {
			return fmt.Errorf("ring serving does not allow overriding %s", flag)
		}
		if field == "headless" {
			if inline {
				return fmt.Errorf("invalid value for %s on a ring", flag)
			}
			values[field] = "true"
			continue
		}
		if !inline {
			i++
			if i == len(flags) || strings.HasPrefix(flags[i], "-") {
				return fmt.Errorf("missing value for %s on a ring", flag)
			}
			value = flags[i]
		}
		if field == "moe-runner" {
			// SGLang translates this value to an expert-spanning all-to-all backend.
			if value == "megamoe" {
				return fmt.Errorf("ring serving cannot verify %s=megamoe", flag)
			}
			continue
		}
		if field == "tp" || field == "pp" {
			size, err := strconv.Atoi(value)
			if err != nil || size < 1 {
				return fmt.Errorf("ring serving requires a positive integer for %s", flag)
			}
			if field == "tp" {
				tp = size
			} else {
				pp = size
			}
			continue
		}
		values[field] = value
	}

	nodes := len(order)
	rank, rankErr := strconv.Atoi(values["node-rank"])
	if values["nnodes"] != strconv.Itoa(nodes) || rankErr != nil || rank < 0 || rank >= nodes ||
		vllm && (values["backend"] != "mp" || values["master-addr"] == "" || values["master-port"] == "" || (values["headless"] != "") != (rank != 0)) ||
		!vllm && values["dist-init-addr"] == "" {
		return fmt.Errorf("invalid native serving rank or rendezvous arguments for the ring")
	}
	if tp == 0 || pp == 0 {
		return fmt.Errorf("ring serving requires explicit tensor and pipeline sizes")
	}
	if tp == nodes && pp == 1 || tp == 1 && pp == nodes {
		return nil
	}
	var uncabled []string
	if tp > 1 && pp > 1 && nodes%tp == 0 && nodes/tp == pp {
		for i := range nodes - tp {
			from, to := order[i], order[i+tp]
			if !slices.ContainsFunc(topology.Rails[from], func(rail fabric.DirectRail) bool { return rail.Peer == to }) {
				uncabled = append(uncabled, from+" to "+to)
			}
		}
	}
	if len(uncabled) > 0 {
		return fmt.Errorf("ring serving requires TP=%d PP=1 or TP=1 PP=%d. TP=%d PP=%d needs uncabled pipeline pairs %s", nodes, nodes, tp, pp, strings.Join(uncabled, ", "))
	}
	return fmt.Errorf("ring serving requires TP=%d PP=1 or TP=1 PP=%d (got TP=%d PP=%d)", nodes, nodes, tp, pp)
}

func rejectUnverifiedRingFlag(flag string) error {
	for _, name := range ringUnsupportedFlags {
		if strings.HasPrefix(name, flag) || strings.HasPrefix(flag, name+".") {
			return fmt.Errorf("ring serving cannot verify %s", flag)
		}
	}
	for _, prefix := range ringUnsupportedFlagPrefixes {
		if strings.HasPrefix(flag, prefix) || strings.HasPrefix(prefix, flag) {
			return fmt.Errorf("ring serving cannot verify %s", flag)
		}
	}
	for name := range ringServingFlags {
		if strings.HasPrefix(name, flag) || strings.HasPrefix(flag, name+".") {
			return fmt.Errorf("ring serving requires explicit parallel and rank options (got %s)", flag)
		}
	}
	if !strings.HasPrefix(flag, "--") {
		for _, prefix := range []string{"-n", "-r", "-tp", "-pp"} {
			if strings.HasPrefix(flag, prefix) {
				return fmt.Errorf("ring serving requires explicit parallel and rank options")
			}
		}
	}
	return nil
}
