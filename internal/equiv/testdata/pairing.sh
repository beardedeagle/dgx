#!/usr/bin/env bash
set -Eeuo pipefail

oracle=$1 go_binary=$2 layout=$3 vote=$4 bus_binary=$5
tools=$(realpath "$(dirname "$0")/pairing-tools.py")

if [[ ! -f /.dockerenv || $(id -u) != 0 || $(ip -o link show | wc -l) != 1 || -n $(ip route show) ]]; then
	echo 'Pairing fixtures require a disposable privileged container with --network none.' >&2
	exit 1
fi

root=$(mktemp -d)
chmod 755 "$root"
declare -a workers=()
cleanup() {
	local status=$?
	if [[ "$layout" == existing-cycle ]]; then
		ip link del fixture-control 2>/dev/null || true
	fi
	for file in "$root"/*/*/{run/sshd.pid,run/dgx-fixture/bus.pid,run/dgx-fixture/daemon.pid,pid}; do
		[[ ! -s "$file" ]] || kill "$(cat "$file")" 2>/dev/null || true
	done
	for pid in "${workers[@]}"; do kill "$pid" 2>/dev/null || true; done
	if ((status)); then
		for log in "$root"/*/pair.log "$root"/*/*/init.log "$root"/*/*/run/dgx-fixture/*.log; do
			if [[ -f "$log" ]]; then
				printf '\n%s\n' "$log"
				if [[ "$log" == */pair.log ]]; then
					sed -n '1,55p' "$log"
				else
					tail -n 30 "$log"
				fi
			fi
		done
	fi
	rm -rf -- "$root"
}
trap cleanup EXIT
trap 'printf "Fixture failed at line %d (%s)\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

mount --make-rprivate /
install -m 755 "$tools" "$root/pairing-tools"
tools=$root/pairing-tools
install -m 755 "$tools" /usr/sbin/ibdev2netdev
install -m 755 "$go_binary" "$root/dgx"
install -m 755 "$bus_binary" "$root/pairing-bus"
install -m 755 /usr/sbin/netplan /usr/share/netplan/dgx-fixture-netplan
cat >"$root/pairing-bus.conf" <<'DBUS'
<busconfig>
  <type>system</type>
  <listen>unix:path=/run/dbus/system_bus_socket</listen>
  <policy context="default">
    <allow user="root"/>
    <allow own="io.netplan.Netplan"/>
    <allow own="org.freedesktop.systemd1"/>
    <allow send_destination="*"/>
    <allow receive_sender="*"/>
  </policy>
</busconfig>
DBUS

in_node() {
	local dir=$1
	shift
	nsenter --target "$(cat "$dir/pid")" --mount --net --uts -- "$@"
}

init_node() {
	local dir=$1 name=$2 i
	mkdir -p "$dir"/{etc,home,lib,run/sshd,run/dbus,run/dgx-fixture}
	cp -a /etc/. "$dir/etc/"
	mkdir -p "$dir/etc/ssh" "$dir/etc/netplan" "$dir/etc/systemd/system/timers.target.wants"
	printf '127.0.0.1 localhost\n127.0.1.1 %s\n' "$name" >"$dir/etc/hosts"
	printf 'dgx-test ALL=(ALL) NOPASSWD: ALL\n' >"$dir/etc/sudoers.d/dgx-fixture"
	chmod 440 "$dir/etc/sudoers.d/dgx-fixture"
	for key in "$dir"/etc/ssh/ssh_host_*; do [[ ! -e "$key" ]] || rm -- "$key"; done
	ssh-keygen -q -t ed25519 -N '' -f "$dir/etc/ssh/ssh_host_ed25519_key"
	mkdir -m 700 "$dir/home/.ssh"
	ssh-keygen -q -t ed25519 -N '' -f "$dir/home/.ssh/id_ed25519"
	printf 'retained=before-pair\n' >"$dir/home/.spark-pair-state"
	chmod 640 "$dir/home/.spark-pair-state"
	chown -R dgx-test:dgx-test "$dir/home"

	unshare --mount --uts --net --fork --kill-child bash -euc '
		dir=$1 name=$2 tools=$3 root=$4
		mount --bind "$dir/etc" /etc
		mount --bind "$dir/lib" /var/lib
		mount --bind "$dir/run" /run
		mount --bind "$dir/home" /home/dgx-test
		mount -t sysfs sysfs /sys
		for command in systemctl systemd-run netplan; do
			mount --bind "$tools" "$(command -v "$command")"
		done
		hostname "$name"
		sysctl -qw "net.ipv4.ping_group_range=0 2147483647"
		passwd -d dgx-test >/dev/null
		dbus-daemon --config-file="$root/pairing-bus.conf" --fork --nopidfile --print-pid=1 >/run/dgx-fixture/daemon.pid
		"$root/pairing-bus" >/run/dgx-fixture/bus.log 2>&1 &
		echo "$!" >/run/dgx-fixture/bus.pid
		for ((i=0; i<50; i++)); do
			[[ ! -e /run/dgx-fixture/bus-ready ]] || break
			sleep .1
		done
		[[ -e /run/dgx-fixture/bus-ready ]]
		echo "$$" >"$dir/pid"
		exec sleep 180
	' pairing "$dir" "$name" "$tools" "$root" >"$dir/init.log" 2>&1 &
	workers+=("$!")
	for ((i=0; i<100; i++)); do
		[[ ! -s "$dir/pid" ]] || return 0
		sleep .1
	done
	return 1
}

connect_nodes() {
	local head=$1 peer=$2 name=$3
	ip link add fixture-head type veth peer name fixture-peer
	ip link set fixture-head netns "$(cat "$head/pid")"
	ip link set fixture-peer netns "$(cat "$peer/pid")"
	in_node "$head" ip link set fixture-head name "$name"
	in_node "$peer" ip link set fixture-peer name "$name"
	in_node "$head" ip link set "$name" up
	in_node "$peer" ip link set "$name" up
}

add_roce_inventory() {
	local dir=$1 iface=${2:-fixture-rail} hca=${3:-mlx5_0}
	mkdir -p "$dir/sys-$iface/device/infiniband/$hca"
	# Keep packet and link state real while supplying the missing PCI inventory.
	in_node "$dir" bash -euc '
		device=$(readlink -f "/sys/class/net/$2")
		for field in address carrier flags mtu; do
			touch "$1/$field"
			mount --bind "$device/$field" "$1/$field"
		done
		mount --rbind "$1" "$device"
	' pairing "$dir/sys-$iface" "$iface"
}

start_ssh() {
	local dir=$1 remote=$2 remote_addr=$3
	install -m 600 -o dgx-test -g dgx-test "$remote/home/.ssh/id_ed25519.pub" "$dir/home/.ssh/authorized_keys"
	printf '%s %s\n' "$remote_addr" "$(cat "$remote/etc/ssh/ssh_host_ed25519_key.pub")" >"$dir/home/.ssh/known_hosts"
	chown dgx-test:dgx-test "$dir/home/.ssh/known_hosts"
	chmod 600 "$dir/home/.ssh/known_hosts"
	cat >"$dir/etc/dgx-fixture-sshd" <<EOF
ListenAddress 0.0.0.0
HostKey /etc/ssh/ssh_host_ed25519_key
PidFile /run/sshd.pid
PasswordAuthentication no
PermitRootLogin no
UsePAM no
SetEnv PATH=/opt/oracle/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ForceCommand /run/dgx-fixture/peer-command
EOF
	install -m 755 "$tools" "$dir/run/dgx-fixture/peer-command"
	in_node "$dir" /usr/sbin/sshd -f /etc/dgx-fixture-sshd -E /run/dgx-fixture/sshd.log
}

run_existing_cycle() {
	local dir=$root/go node peer i next rail decision result=0 expected=0
	local -a nodes=() addresses=()
	mkdir "$dir"
	ip link add fixture-control type bridge
	ip link set fixture-control up
	for i in 0 1 2 3; do
		node=$dir/node-$i
		nodes+=("$node")
		addresses+=("192.0.2.$((i+11))")
		init_node "$node" "spark-$i"
		ip link add "lan-$i" type veth peer name fixture-lan
		ip link set "lan-$i" master fixture-control
		ip link set "lan-$i" up
		ip link set fixture-lan netns "$(cat "$node/pid")"
		in_node "$node" ip link set lo up
		in_node "$node" ip link set fixture-lan up
		in_node "$node" ip address add "${addresses[i]}/24" dev fixture-lan
	done
	for i in 0 1 2 3; do
		next=$(((i+1)%4))
		node=${nodes[i]} peer=${nodes[next]}
		ip link add fixture-rail0 type veth peer name fixture-rail1
		ip link set fixture-rail0 netns "$(cat "$node/pid")"
		ip link set fixture-rail1 netns "$(cat "$peer/pid")"
		in_node "$node" ip link set fixture-rail0 up
		in_node "$peer" ip link set fixture-rail1 up
		in_node "$node" ip address add "198.18.$i.1/30" dev fixture-rail0
		in_node "$peer" ip address add "198.18.$i.2/30" dev fixture-rail1
	done
	for i in 0 1 2 3; do
		node=${nodes[i]}
		for rail in 0 1; do
			add_roce_inventory "$node" "fixture-rail$rail" "mlx5_$rail"
			in_node "$node" ip -o -4 address show dev "fixture-rail$rail" >"$node/before-rail$rail"
			in_node "$node" cat "/sys/class/net/fixture-rail$rail/mtu" >"$node/before-mtu$rail"
		done
		printf '# NVIDIA Sync retains this fixture\n' >"$node/etc/netplan/99-nvidia-sync-cluster.yaml"
		cp "$node/etc/netplan/99-nvidia-sync-cluster.yaml" "$node/sync-before"
		cp "$node/etc/hosts" "$node/before-hosts"
		cp "$node/home/.spark-pair-state" "$node/before-state"
		# Only the head opens the initial management sessions.
		start_ssh "$node" "${nodes[0]}" "${addresses[0]}"
	done
	node=${nodes[0]}
	for i in 1 2 3; do
		printf '%s %s\n' "${addresses[i]}" "$(cat "${nodes[i]}/etc/ssh/ssh_host_ed25519_key.pub")" >>"$node/home/.ssh/known_hosts"
	done
	if [[ "$vote" == reject ]]; then
		touch "${nodes[3]}/run/dgx-fixture/reject-vote"
		expected=1
	fi
	in_node "$node" timeout 70s runuser -u dgx-test -- env DGX_LIVE_SSH=0 \
		"$root/dgx" pair --existing-fabric "${addresses[@]:1}" >"$dir/pair.log" 2>&1 || result=$?
	[[ $result == "$expected" ]]
	for node in "${nodes[@]}"; do
		[[ ! -e "$node/etc/netplan/40-spark-direct.yaml" && ! -e "$node/etc/netplan/40-cx7.yaml" ]]
		cmp "$node/sync-before" "$node/etc/netplan/99-nvidia-sync-cluster.yaml"
		for rail in 0 1; do
			in_node "$node" ip -o -4 address show dev "fixture-rail$rail" | cmp "$node/before-rail$rail" -
			in_node "$node" cat "/sys/class/net/fixture-rail$rail/mtu" | cmp "$node/before-mtu$rail" -
		done
		read -r _ decision <"$(find "$node/home/.dgx-logs" -maxdepth 1 -name 'decision-*')"
		if [[ "$vote" == reject ]]; then
			[[ "$decision" == abort ]]
			cmp "$node/before-state" "$node/home/.spark-pair-state"
			cmp "$node/before-hosts" "$node/etc/hosts"
		else
			[[ "$decision" == 'accepted done' ]]
			cmp "${nodes[0]}/home/.spark-pair-state" "$node/home/.spark-pair-state"
			grep -Fxq 'fabric_layout=existing' "$node/home/.spark-pair-state"
			grep -Fq 'dgx_direct_topology=' "$node/home/.spark-pair-state"
			grep -Fxq 'export NCCL_ALGO=Ring' "$node/home/.spark-fabric.env"
			grep -Fxq 'export NCCL_RUNTIME_CONNECT=1' "$node/home/.spark-fabric.env"
			grep -Fxq 'export NCCL_CUMEM_ENABLE=1' "$node/home/.spark-fabric.env"
		fi
	done
	if [[ "$vote" == accept ]]; then
		grep -Fq 'spark-2-mgmt' "${nodes[0]}/etc/hosts"
		if grep -Fq 'spark-2-cx' "${nodes[0]}/etc/hosts"; then return 1; fi
		[[ $(grep -c 'fixture-rail[01] ->.* verified' "$dir/pair.log") == 8 ]]
	fi
}

artifact_summary() {
	local dir=$1 entry=$2
	# Versions, timestamps, newly generated keys and run IDs vary by execution.
	local omit='paired_at|script_version'
	if [[ "$layout" == direct && "$entry" == go ]]; then
		omit+='|dgx_direct_topology'
	fi
	sed -E "/^($omit)=/d" "$dir/home/.spark-pair-state" | sort
	cat "$dir/etc/hosts"
	if [[ "$layout" == direct ]]; then
		# The two implementations identify their own generated file.
		sed '1s/^# Managed by \(spark-pair-setup\|dgx\) direct mesh$/# Managed direct mesh/' "$dir/etc/netplan/40-spark-direct.yaml"
	elif [[ "$layout" == switched ]]; then
		cat "$dir/etc/netplan/40-cx7.yaml"
	fi
}

assert_direct_topology() {
	local head=$1 peer=$2
	python3 - "$head/home/.spark-pair-state" \
		"$(in_node "$head" cat /sys/class/net/fixture-rail/address)" \
		"$(in_node "$peer" cat /sys/class/net/fixture-rail/address)" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    state = dict(line.rstrip("\n").split("=", 1) for line in stream)
    stream.seek(0)
    assert sum(line.startswith("dgx_direct_topology=") for line in stream) == 1
record = json.loads(state["dgx_direct_topology"])
assert state["paired_at"] and record == {
    "paired_at": state["paired_at"],
    "rails": {
        "spark-one": [{"interface": "fixture-rail", "peer": "spark-two", "peer_mac": sys.argv[3]}],
        "spark-two": [{"interface": "fixture-rail", "peer": "spark-one", "peer_mac": sys.argv[2]}],
    },
}, record
PY
}

retry_accepted_pair() {
	local head=$1 peer=$2 log=$3 recovery=$4 log_name=$5
	shift 5
	local logdir=$head/home/$log_name
	local record run decision status=0
	record=$(find "$logdir" -maxdepth 1 -name 'decision-*')
	read -r run decision <"$record"
	[[ "$run" =~ ^[a-f0-9]{32}$ && "$decision" == accepted ]]
	[[ -d "$logdir/accepted-$run" && -f "$peer/home/$log_name/run-$run/prepared" ]]
	if [[ "$layout" == direct ]]; then
		[[ -f "$head/lib/spark-pair-mesh/accepted-$run" && ! -e "$head/lib/spark-pair-mesh/active" ]]
	fi
	printf '\nRecover while peer commit is unavailable\n' >>"$log"
	in_node "$head" timeout 20s runuser -u dgx-test -- "$@" "$recovery" "$run" >>"$log" 2>&1 || status=$?
	[[ "$status" == 1 && $(cat "$record") == "$run accepted" && -d "$logdir/accepted-$run" ]]
	rm "$peer/run/dgx-fixture/reject-commit"
	printf '\nRecover after the peer can commit\n' >>"$log"
	in_node "$head" timeout 20s runuser -u dgx-test -- "$@" "$recovery" "$run" >>"$log" 2>&1
	[[ ! -e "$logdir/accepted-$run" ]]
}

run_pair() {
	local entry=$1
	shift
	local dir=$root/$entry head=$root/$entry/head peer=$root/$entry/peer
	local head_addr=192.0.2.11 peer_addr=192.0.2.12 result=0 expected=0
	local log_name=.dgx-logs
	if [[ "$entry" == oracle ]]; then log_name=.spark-pair-logs; fi
	local -a layout_flags=()
	if [[ "$layout" != switched ]]; then layout_flags=("--$layout"); fi
	mkdir "$dir"
	init_node "$head" spark-one
	init_node "$peer" spark-two
	connect_nodes "$head" "$peer" fixture-lan
	connect_nodes "$head" "$peer" fixture-rail
	for node in "$head" "$peer"; do
		in_node "$node" ip link set lo up
		add_roce_inventory "$node"
	done
	in_node "$head" ip addr add "$head_addr/24" dev fixture-lan
	in_node "$peer" ip addr add "$peer_addr/24" dev fixture-lan
	if [[ "$layout" == existing-fabric ]]; then
		in_node "$head" ip addr add 198.51.100.11/24 dev fixture-rail
		in_node "$peer" ip addr add 198.51.100.12/24 dev fixture-rail
	fi
	start_ssh "$head" "$peer" "$peer_addr"
	start_ssh "$peer" "$head" "$head_addr"
	for node in "$head" "$peer"; do
		cp -a "$node/home/.ssh" "$node/before-ssh"
		cp -a "$node/home/.spark-pair-state" "$node/before-state"
		cp "$node/etc/hosts" "$node/before-hosts"
		in_node "$node" ip -o -4 address show dev fixture-rail >"$node/before-rail"
		in_node "$node" cat /sys/class/net/fixture-rail/mtu >"$node/before-mtu"
	done
	if [[ "$vote" == reject ]]; then
		touch "$peer/run/dgx-fixture/reject-vote"
		expected=1
	elif [[ "$vote" == commit-retry ]]; then
		touch "$peer/run/dgx-fixture/reject-commit"
		expected=1
	fi
	in_node "$head" timeout 70s runuser -u dgx-test -- env DGX_LIVE_SSH=0 \
		PATH=/opt/oracle/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
		"$@" pair "$peer_addr" "${layout_flags[@]}" >"$dir/pair.log" 2>&1 || result=$?
	[[ $result == "$expected" ]]
	if [[ "$vote" == commit-retry ]]; then
		local recovery=recover
		if [[ "$entry" == oracle ]]; then recovery=_rollback-local; fi
		retry_accepted_pair "$head" "$peer" "$dir/pair.log" "$recovery" "$log_name" "$@"
	fi
	local decision run record coordinator_run
	local alias_suffix=mgmt
	if [[ "$layout" == switched ]]; then alias_suffix=cx0; fi
	for node in "$head" "$peer"; do
		local logdir=$node/home/$log_name
		[[ ! -e "$logdir/active" ]]
		# The reference leaves its script after a rejected vote. Go retires it once rollback succeeds.
		if [[ "$entry" == go || "$vote" != reject ]]; then
			[[ -z $(find "$logdir" -maxdepth 1 -name 'peer.*' -print -quit) ]]
		fi
		record=$(find "$logdir" -maxdepth 1 -name 'decision-*')
		[[ -n "$record" ]]
		read -r run decision <"$record"
		[[ "$run" =~ ^[a-f0-9]{32}$ && "$record" == "$logdir/decision-$run" ]]
		if [[ "$node" == "$head" ]]; then coordinator_run=$run; else [[ "$run" == "$coordinator_run" ]]; fi
		if [[ "$vote" != reject ]]; then
			[[ "$decision" == 'accepted done' ]]
			grep -Fxq 'roster=spark-one=1 spark-two=2' "$node/home/.spark-pair-state"
			grep -Fq "spark-one-$alias_suffix" "$node/home/.ssh/known_hosts"
			grep -Fq "spark-two-$alias_suffix" "$node/home/.ssh/known_hosts"
			artifact_summary "$node" "$entry" >"$node/summary"
		else
			[[ "$decision" == abort ]]
			cmp "$node/before-state" "$node/home/.spark-pair-state"
			[[ $(stat -c %a "$node/home/.spark-pair-state") == 640 ]]
			diff -r "$node/before-ssh" "$node/home/.ssh"
			cmp "$node/before-hosts" "$node/etc/hosts"
			[[ ! -e "$node/etc/netplan/40-spark-direct.yaml" ]]
			[[ ! -e "$node/etc/netplan/40-cx7.yaml" ]]
			[[ ! -e "$node/lib/spark-pair-mesh/active" ]]
		fi
		if [[ "$vote" == reject || "$layout" == existing-fabric ]]; then
			in_node "$node" ip -o -4 address show dev fixture-rail | cmp "$node/before-rail" -
			in_node "$node" cat /sys/class/net/fixture-rail/mtu | cmp "$node/before-mtu" -
		fi
	done
	if [[ "$vote" != reject ]]; then
		cmp "$head/home/.spark-pair-state" "$peer/home/.spark-pair-state"
		if [[ "$layout" == direct && "$entry" == go ]]; then
			assert_direct_topology "$head" "$peer"
		fi
	else
		grep -Fxq 'roster=spark-one=1 spark-two=2' "$peer/home/rejected-vote-state"
		for attempt in 1 2; do
			printf '\nRecovery attempt %s\n' "$attempt" >>"$dir/pair.log"
			in_node "$head" timeout 20s runuser -u dgx-test -- "$@" _rollback-local "$coordinator_run" --coordinator \
				>>"$dir/pair.log" 2>&1
		done
		[[ ! -e "$head/home/$log_name/active" && ! -e "$peer/home/$log_name/active" ]]
	fi
}

check_privileged_mtu() {
	local node=$root/go/head installed=/usr/local/bin/dgx config=$root/go/head/etc/netplan/40-spark-direct.yaml
	local token=12345678-9abc-4def-a123-456789abcdef stale=12345678-9abc-4def-b123-456789abcdef before
	mkdir -m 755 "$node/bin"
	in_node "$node" mount --bind "$node/bin" /usr/local/bin
	in_node "$node" runuser -u dgx-test -- "$root/dgx" harden-sudo
	cmp "$root/dgx" "$node/bin/dgx"
	[[ $(stat -c '%u:%g:%a' "$node/bin/dgx") == 0:0:755 ]]
	local inode
	inode=$(stat -c '%i' "$node/bin/dgx")
	in_node "$node" runuser -u dgx-test -- "$root/dgx" harden-sudo
	[[ $(stat -c '%i' "$node/bin/dgx") == "$inode" ]]
	in_node "$node" runuser -u dgx-test -- "$installed" harden-sudo
	[[ $(stat -c '%i' "$node/bin/dgx") == "$inode" ]]
	in_node "$node" runuser -u dgx-test -- "$installed" --version
	if in_node "$node" runuser -u dgx-test -- "$installed" _net-reset --ownership; then return 1; fi
	in_node "$node" mv /etc/sudoers.d/dgx-fixture /run/dgx-fixture/bootstrap-sudoers
	local -a user_sudo=(runuser -u dgx-test -- sudo -n)
	[[ $(in_node "$node" "${user_sudo[@]}" -- "$installed" _net-reset --ownership) == direct ]]
	in_node "$node" "${user_sudo[@]}" -l -- "$installed" _net-reset >/dev/null
	if in_node "$node" "${user_sudo[@]}" -l -- "$installed" --help; then return 1; fi
	if in_node "$node" "${user_sudo[@]}" -l -- "$installed" _run-command; then return 1; fi
	if in_node "$node" "${user_sudo[@]}" -l -- "$installed" _apply-mtu apply "$token" 1600 persist extra; then return 1; fi
	cp -p "$config" "$root/mtu-before"
	before=$(in_node "$node" cat /sys/class/net/fixture-rail/mtu)
	local -a elevated=("${user_sudo[@]}" -- "$installed" _apply-mtu)
	[[ $(in_node "$node" "${elevated[@]}" version direct) == 4 ]]
	mv "$config" "$root/mtu-config"
	if in_node "$node" "${elevated[@]}" version direct; then return 1; fi
	sed '/^# Managed by dgx direct mesh$/d' "$root/mtu-config" >"$config"
	if in_node "$node" "${elevated[@]}" version direct; then return 1; fi
	mv "$root/mtu-config" "$config"
	local switched=${config%/*}/40-cx7.yaml
	[[ ! -e "$switched" ]]
	touch "$switched"
	if in_node "$node" "${elevated[@]}" version direct; then return 1; fi
	rm -- "$switched"
	[[ $(in_node "$node" cat /sys/class/net/fixture-rail/mtu) == "$before" ]]
	[[ ! -e "$node/lib/spark-pair-mtu" ]]
	in_node "$node" "${elevated[@]}" begin "$token"
	in_node "$node" "${elevated[@]}" apply "$token" 1600 persist
	[[ $(in_node "$node" cat /sys/class/net/fixture-rail/mtu) == 1600 ]]
	python3 - "$config" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as stream:
    mtu = yaml.safe_load(stream)["network"]["ethernets"]["fixture-rail"]["mtu"]
if mtu != 1600:
    raise SystemExit(f"fixture-rail persisted MTU is {mtu}, want 1600")
PY
	if in_node "$node" "${elevated[@]}" restore "$stale"; then return 1; fi
	[[ $(in_node "$node" cat /sys/class/net/fixture-rail/mtu) == 1600 ]]
	in_node "$node" "${elevated[@]}" restore "$token"
	in_node "$node" "${elevated[@]}" restore "$token"
	[[ $(in_node "$node" cat /sys/class/net/fixture-rail/mtu) == "$before" ]]
	cmp "$root/mtu-before" "$config"
	[[ $(stat -c '%a:%u:%g:%y' "$config") == "$(stat -c '%a:%u:%g:%y' "$root/mtu-before")" ]]
	in_node "$node" mv /run/dgx-fixture/bootstrap-sudoers /etc/sudoers.d/dgx-fixture
	in_node "$node" runuser -u dgx-test -- "$installed" _purge-local access
	[[ ! -e "$node/etc/sudoers.d/spark-pair" ]]
	cmp "$root/dgx" "$node/bin/dgx"
}

if [[ "$layout" == existing-cycle ]]; then
	run_existing_cycle
	exit
fi
run_pair oracle bash "$oracle"
run_pair go "$root/dgx"
if [[ "$vote" != reject ]]; then
	for rank in head peer; do diff -u "$root/oracle/$rank/summary" "$root/go/$rank/summary"; done
fi
if [[ "$layout" == direct && "$vote" == accept ]]; then
	check_privileged_mtu >>"$root/go/pair.log" 2>&1
fi
