package systemd

import (
	"reflect"
	"testing"
	"time"

	"github.com/godbus/dbus/v5"
)

func TestTransientUnitProperties(t *testing.T) {
	fake, client := newFakeBus()
	command := []string{"/fixture/dgx", "_mesh-probe", "/home/$operator/run"}
	if err := client.StartTransientService("spark-mesh-probe.service", command, "1000", "1000", 1<<13, 630*time.Second); err != nil {
		t.Fatal(err)
	}
	if err := client.StartTransientTimer("spark-mesh-wake.timer", command, 10*time.Minute, time.Second); err != nil {
		t.Fatal(err)
	}
	calls := fake.findCalls(managerInterface + ".StartTransientUnit")
	if len(calls) != 2 {
		t.Fatalf("transient calls = %v", calls)
	}
	for _, call := range calls {
		if got := dbus.SignatureOf(call.args...).String(); got != "ssa(sv)a(sa(sv))" {
			t.Fatalf("StartTransientUnit signature = %q", got)
		}
	}
	service := propertiesByName(calls[0].args[2].([]property))
	if !reflect.DeepEqual(service["ExecStartEx"], []execStart{{command[0], command, []string{"no-env-expand"}}}) ||
		service["RuntimeMaxUSec"] != uint64(630000000) || service["AmbientCapabilities"] != uint64(1<<13) || service["NoNewPrivileges"] != true {
		t.Fatalf("probe service properties = %v", service)
	}
	timer := propertiesByName(calls[1].args[2].([]property))
	aux := calls[1].args[3].([]transientUnit)
	if !reflect.DeepEqual(timer["TimersMonotonic"], []monotonicTimer{{"OnActiveSec", 600000000}}) ||
		timer["AccuracyUSec"] != uint64(1000000) || len(aux) != 1 || aux[0].Name != "spark-mesh-wake.service" {
		t.Fatalf("wake timer properties = %v, aux = %v", timer, aux)
	}
}

func propertiesByName(properties []property) map[string]any {
	out := make(map[string]any, len(properties))
	for _, item := range properties {
		out[item.Name] = item.Value.Value()
	}
	return out
}
