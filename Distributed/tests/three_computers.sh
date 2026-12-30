#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A main computer and two workers, each in a network namespace of Linux, with the rate and the latency of a home network.
#
#   three_computers.sh PPOKIT_RUN PPOKitNetworkTests PPOKIT_WORKER
#
# PC-Salon is on the network of the main computer and finds it by itself. PC-Bureau is behind a router, where announcements
# do not pass: it is given the address. Then the cable of PC-Salon is pulled. Needs root; exits with 77 without it.
# RATE and DELAY change the network, which is imposed when the kernel has netem.
set -euo pipefail

run=$(realpath "$1") tests=$(realpath "$2") worker=$(realpath "$3")
rate=${RATE:-100mbit} delay=${DELAY:-2ms}
id=ppo$$
work=$(mktemp -d)

clean() {
    status=$?
    # The programs of the namespaces, which are all ours.
    for name in main salon bureau; do
        ip netns pids "$id-$name" 2>/dev/null | xargs -r kill 2>/dev/null || true
    done
    wait 2>/dev/null || true
    for name in main salon bureau router; do ip netns delete "$id-$name" 2>/dev/null || true; done
    [ "$status" = 0 ] || [ "$status" = 77 ] || tail -n 20 "$work"/*.log || true
    rm -rf "$work"
}
trap clean EXIT
fail() { echo "FAILED: $*" >&2; exit 1; }
# await SECONDS COMMAND...
await() {
    local tries=$(($1 * 10))
    shift
    until "$@"; do
        tries=$((tries - 1))
        [ "$tries" -gt 0 ] || return 1
        sleep 0.1
    done
}

if ! command -v ip >/dev/null || ! ip netns add "$id-router" 2>/dev/null; then
    echo "SKIPPED: network namespaces need root and iproute2"
    exit 77
fi
router() { ip -n "$id-router" "$@"; }
router link set lo up
router link add home type bridge
router addr add 10.47.1.1/24 dev home
router link set home up
ip netns exec "$id-router" sh -c 'echo 1 > /proc/sys/net/ipv4/ip_forward'

imposed=yes
# plug NAME ADDRESS GATEWAY: a computer, and its cable to the router.
plug() {
    ip netns add "$id-$1"
    ip -n "$id-$1" link set lo up
    ip link add eth0 netns "$id-$1" type veth peer name "$1" netns "$id-router"
    ip -n "$id-$1" addr add "$2/24" broadcast + dev eth0
    ip -n "$id-$1" link set eth0 up
    router link set "$1" up
    ip -n "$id-$1" route add default via "$3"
    ip netns exec "$id-$1" tc qdisc add dev eth0 root netem delay "$delay" rate "$rate" 2>/dev/null || imposed=no
    ip netns exec "$id-router" tc qdisc add dev "$1" root netem delay "$delay" rate "$rate" 2>/dev/null || imposed=no
}
plug main 10.47.1.10 10.47.1.1
plug salon 10.47.1.11 10.47.1.1
plug bureau 10.47.2.12 10.47.2.1
router link set main master home
router link set salon master home
router addr add 10.47.2.1/24 dev bureau
[ $imposed = yes ] && echo "network: $rate, $delay each way" || echo "network: without its rate and latency, this kernel has no netem"

on() {
    local name=$1
    shift
    PPOKIT_COMPUTERS_DIR="$work/computers" ip netns exec "$id-$name" "$@"
}
start_worker() {
    on "$1" "$worker" --no-window --allow-project always --config "$work/$1" --name "PC-$1" "${@:2}" >"$work/$1.log" 2>&1 &
}
start_worker salon
start_worker bureau --connect 10.47.1.10
code() { sed -n 's/^Code: //p' "$work/$1.log"; }
has_code() { [ -n "$(code "$1")" ]; }
for name in salon bureau; do
    await 10 has_code "$name" || fail "PC-$name does not start"
    on main "$run" computers add "$(code "$name")" || fail "PC-$name is not found"
done
on main "$run" computers list | tee "$work/list.log"
[ "$(grep -c ready "$work/list.log")" = 2 ] || fail "two computers are ready"
for name in salon bureau; do on main "$run" computers test "PC-$name" || fail "PC-$name is not measured"; done

mkdir -p "$work/packed/game"
echo '{}' >"$work/packed/game/project.json"
on main "$tests" main "$work/packed" "$work/report" >"$work/main.log" 2>&1 &
main=$!
await 30 test -f "$work/report" || fail "the main program does not start"
[ "$(wc -l <"$work/report")" = 2 ] || fail "the main program works with both"
program=$(head -n 1 "$work/report")
[ -d "/proc/$program" ] || fail "a program runs on PC-salon"
pulled=$(date +%s)
router link set salon down
wait "$main" || fail "the main program does not see that a cable was pulled"
echo "$(cat "$work/report.lost"), after $(($(date +%s) - pulled)) s"
grep -q PC-salon "$work/report.lost" || fail "PC-salon is the one that was lost"
gone() { [ ! -d "/proc/$program" ]; }
await 20 gone || fail "a program is left on PC-salon"
router link set salon up
await 20 sh -c "PPOKIT_COMPUTERS_DIR='$work/computers' ip netns exec $id-main '$run' computers list | grep -q 'PC-salon.*ready'" || fail "PC-salon does not come back"
echo "three computers: found, paired, measured, one lost and back"
