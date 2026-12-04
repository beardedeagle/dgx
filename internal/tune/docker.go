package tune

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// Docker merge: oracle-identical daemon.json tuning. Kept in this package
// (rather than the sysctl transformers) because the ordered, precision-
// preserving merge is its own surface: keys render in oracle order and
// integers keep their exact decimal value.

// ordObj is an order-preserving JSON object.
type ordObj struct {
	keys []string
	vals map[string]any
}

// MergeDockerDaemonJSON merges the tune-docker settings into existing,
// mirroring the daemon merge: missing keys take the tuned defaults while
// present values are kept, log-opts defaults apply for the json-file and
// local drivers, and the ulimits are always replaced. Key order follows
// the oracle and integers preserve their exact decimal value, so large
// integers survive the round-trip.
//
// Args: existing is the current daemon.json bytes (nil for a missing file).
//
// Returns: the merged JSON with two-space indent and no trailing newline,
// or an error naming the malformed configuration. A present-but-empty file
// is rejected rather than treated as {}: the oracle seeds "{}" only when
// the file is absent.
func MergeDockerDaemonJSON(existing []byte) ([]byte, error) {
	cur := newOrdObj()
	if existing == nil {
		// Absent file stands in as {} like the oracle seeds it.
	} else {
		trimmed := bytes.TrimSpace(existing)
		if len(trimmed) == 0 {
			return nil, fmt.Errorf("tune: tune-docker: invalid JSON")
		}
		if trimmed[0] != '{' {
			return nil, fmt.Errorf("tune: tune-docker: top-level must be an object")
		}
		parsed, err := parseOrdJSON(trimmed)
		if err != nil {
			return nil, fmt.Errorf("tune: tune-docker: invalid JSON: %v", err)
		}
		obj, ok := parsed.(*ordObj)
		if !ok {
			return nil, fmt.Errorf("tune: tune-docker: top-level must be an object")
		}
		cur = obj
	}
	if lo, ok := lookupOrd(cur, "log-opts"); ok {
		if _, ok := lo.(*ordObj); !ok {
			return nil, fmt.Errorf("tune: tune-docker: log-opts must be an object")
		}
	}
	driver := setDefaultOrd(cur, "log-driver", "json-file")
	if s, ok := driver.(string); ok && (s == "json-file" || s == "local") {
		loRaw, ok := lookupOrd(cur, "log-opts")
		if !ok {
			loRaw = setDefaultOrd(cur, "log-opts", newOrdObj())
		}
		lo := loRaw.(*ordObj)
		setDefaultOrd(lo, "max-size", "50m")
		setDefaultOrd(lo, "max-file", "3")
	}
	setDefaultOrd(cur, "live-restore", true)
	setDefaultOrd(cur, "userland-proxy", false)
	setDefaultOrd(cur, "max-concurrent-downloads", json.Number("6"))
	if duRaw, ok := lookupOrd(cur, "default-ulimits"); ok {
		du, ok := duRaw.(*ordObj)
		if !ok {
			return nil, fmt.Errorf("tune: tune-docker: default-ulimits must be an object")
		}
		setOrd(du, "nofile", ulimitOrd("nofile", "1048576"))
		setOrd(du, "memlock", ulimitOrd("memlock", "-1"))
	} else {
		du := newOrdObj()
		setOrd(du, "nofile", ulimitOrd("nofile", "1048576"))
		setOrd(du, "memlock", ulimitOrd("memlock", "-1"))
		setOrd(cur, "default-ulimits", du)
	}
	var buf bytes.Buffer
	if err := renderOrd(&buf, cur, 0); err != nil {
		return nil, fmt.Errorf("tune: tune-docker: render merged config: %v", err)
	}
	return buf.Bytes(), nil
}

func newOrdObj() *ordObj { return &ordObj{vals: map[string]any{}} }

func lookupOrd(o *ordObj, key string) (any, bool) {
	v, ok := o.vals[key]
	return v, ok
}

func setOrd(o *ordObj, key string, val any) {
	if _, ok := o.vals[key]; !ok {
		o.keys = append(o.keys, key)
	}
	o.vals[key] = val
}

func setDefaultOrd(o *ordObj, key string, def any) any {
	if v, ok := o.vals[key]; ok {
		return v
	}
	o.keys = append(o.keys, key)
	o.vals[key] = def
	return def
}

func ulimitOrd(name, hardSoft string) *ordObj {
	o := newOrdObj()
	setOrd(o, "Name", name)
	setOrd(o, "Hard", json.Number(hardSoft))
	setOrd(o, "Soft", json.Number(hardSoft))
	return o
}

func parseOrdJSON(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	v, err := parseOrdValue(dec)
	if err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("trailing data")
	}
	return v, nil
}

func parseOrdValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			obj := newOrdObj()
			for dec.More() {
				ktok, err := dec.Token()
				if err != nil {
					return nil, err
				}
				key, ok := ktok.(string)
				if !ok {
					return nil, fmt.Errorf("invalid object key")
				}
				val, err := parseOrdValue(dec)
				if err != nil {
					return nil, err
				}
				setOrd(obj, key, val)
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return obj, nil
		case '[':
			var arr []any
			arr = []any{}
			for dec.More() {
				val, err := parseOrdValue(dec)
				if err != nil {
					return nil, err
				}
				arr = append(arr, val)
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return arr, nil
		}
		return nil, fmt.Errorf("unexpected delimiter %q", t)
	case string, bool, nil, json.Number:
		return t, nil
	case float64:
		return json.Number(fmt.Sprintf("%v", t)), nil
	}
	return nil, fmt.Errorf("unexpected token %T", tok)
}

func renderOrd(buf *bytes.Buffer, v any, depth int) error {
	switch val := v.(type) {
	case *ordObj:
		if len(val.keys) == 0 {
			buf.WriteString("{}")
			return nil
		}
		buf.WriteString("{\n")
		for i, key := range val.keys {
			buf.WriteString(strings.Repeat("  ", depth+1))
			raw, err := json.Marshal(key)
			if err != nil {
				return err
			}
			buf.Write(raw)
			buf.WriteString(": ")
			if err := renderOrd(buf, val.vals[key], depth+1); err != nil {
				return err
			}
			if i+1 < len(val.keys) {
				buf.WriteString(",")
			}
			buf.WriteString("\n")
		}
		buf.WriteString(strings.Repeat("  ", depth))
		buf.WriteString("}")
		return nil
	case []any:
		if len(val) == 0 {
			buf.WriteString("[]")
			return nil
		}
		buf.WriteString("[\n")
		for i, elem := range val {
			buf.WriteString(strings.Repeat("  ", depth+1))
			if err := renderOrd(buf, elem, depth+1); err != nil {
				return err
			}
			if i+1 < len(val) {
				buf.WriteString(",")
			}
			buf.WriteString("\n")
		}
		buf.WriteString(strings.Repeat("  ", depth))
		buf.WriteString("]")
		return nil
	case string:
		raw, err := json.Marshal(val)
		if err != nil {
			return err
		}
		buf.Write(raw)
		return nil
	case json.Number:
		buf.WriteString(val.String())
		return nil
	case bool:
		if val {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
		return nil
	case nil:
		buf.WriteString("null")
		return nil
	}
	return fmt.Errorf("unsupported JSON value %T", v)
}
