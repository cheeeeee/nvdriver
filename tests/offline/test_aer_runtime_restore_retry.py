#!/usr/bin/env python3
"""Offline C-compile unit test for bounded-slice retry in nv_rs_rmapi_restore_runtime_bar1_seq()."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def extract_function(rel_path: str, ret_type: str, name: str) -> str:
    source = (ROOT / rel_path).read_text()
    pattern = rf"(?m)^{re.escape(ret_type)} {re.escape(name)}\([\s\S]*?\n\}}"
    match = re.search(pattern, source)
    if not match:
        raise AssertionError(f"could not find `{ret_type} {name}` in {rel_path}")
    return match.group()


FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>

typedef uint32_t u32;
typedef uint64_t u64;

#define NV_RS_BAR1_OP_RESTORE_RUNTIME 7U

struct mutex { bool locked; };
struct rw_semaphore { int readers; };

static unsigned long jiffies = 10;
static struct mutex nv_rs_bar1_op_locks[2];
static struct rw_semaphore nv_rs_modeset_bar1_revoke_rwsem;
static int test_slot = 0;
static u64 test_seq = 5;
static int calls;
static int sleeps;
static int busy_before_ok;
static int op_lock_timeouts;
static int rwsem_timeouts;
static bool bump_seq_on_sleep;
static bool saw_bad_flags;

static unsigned long msecs_to_jiffies(unsigned int ms) { return ms / 10; }
static int nv_rs_bar1_gpu_slot(u32 gpu_id) { (void)gpu_id; return test_slot; }
static u64 nv_rs_rmapi_runtime_bar1_seq(u32 gpu_id) { (void)gpu_id; return test_seq; }

static bool nv_rs_mutex_lock_until(struct mutex *m, unsigned long deadline)
{
    assert(!m->locked);
    assert(deadline > jiffies);
    if (op_lock_timeouts > 0) {
        op_lock_timeouts--;
        return false;
    }
    m->locked = true;
    return true;
}
static void mutex_unlock(struct mutex *m) { assert(m->locked); m->locked = false; }
static bool nv_rs_down_read_until(struct rw_semaphore *s, unsigned long deadline)
{
    assert(deadline > jiffies);
    if (rwsem_timeouts > 0) {
        rwsem_timeouts--;
        return false;
    }
    s->readers++;
    return true;
}
static void up_read(struct rw_semaphore *s) { assert(s->readers > 0); s->readers--; }

static void msleep(unsigned int ms)
{
    (void)ms;
    assert(!nv_rs_bar1_op_locks[0].locked);
    assert(nv_rs_modeset_bar1_revoke_rwsem.readers == 0);
    sleeps++;
    if (bump_seq_on_sleep)
        test_seq++;
}

static int (*nv_rs_modeset_bar1_revoke_fn)(u32 gpu_id, u32 op,
                                           bool has_deadline, unsigned long deadline);

static int fake_revoke(u32 gpu_id, u32 op, bool has_deadline, unsigned long deadline)
{
    (void)gpu_id;
    assert(op == NV_RS_BAR1_OP_RESTORE_RUNTIME);
    if (!has_deadline || deadline <= jiffies)
        saw_bad_flags = true;
    calls++;
    if (busy_before_ok > 0) {
        busy_before_ok--;
        return -EBUSY;
    }
    return 0;
}
"""

CHECKS = r"""
int main(void)
{
    nv_rs_modeset_bar1_revoke_fn = fake_revoke;

    /* 1. Transient -EBUSY yields locks between bounded slices and retries to success. */
    calls = 0; sleeps = 0; busy_before_ok = 2; bump_seq_on_sleep = false; test_seq = 5;
    nv_rs_rmapi_restore_runtime_bar1_seq(0x101u, 5u);
    assert(calls == 3 && sleeps == 2);
    assert(!saw_bad_flags);
    assert(!nv_rs_bar1_op_locks[0].locked);
    assert(nv_rs_modeset_bar1_revoke_rwsem.readers == 0);

    /* 2. If runtime_bar1_seq advances while locks are released after -EBUSY, stop retrying. */
    calls = 0; sleeps = 0; busy_before_ok = 5; bump_seq_on_sleep = true; test_seq = 5;
    nv_rs_rmapi_restore_runtime_bar1_seq(0x101u, 5u);
    assert(calls == 1 && sleeps == 1);
    assert(!nv_rs_bar1_op_locks[0].locked);
    assert(nv_rs_modeset_bar1_revoke_rwsem.readers == 0);

    /* 3. op-lock timeout retries cleanly without calling revoke_fn or holding locks. */
    calls = 0; sleeps = 0; busy_before_ok = 0; op_lock_timeouts = 2; rwsem_timeouts = 0;
    bump_seq_on_sleep = false; test_seq = 5;
    nv_rs_rmapi_restore_runtime_bar1_seq(0x101u, 5u);
    assert(calls == 1 && sleeps == 2);
    assert(!nv_rs_bar1_op_locks[0].locked);
    assert(nv_rs_modeset_bar1_revoke_rwsem.readers == 0);

    /* 4. rwsem timeout releases op-lock and stops if runtime_bar1_seq advances during sleep. */
    calls = 0; sleeps = 0; busy_before_ok = 0; op_lock_timeouts = 0; rwsem_timeouts = 1;
    bump_seq_on_sleep = true; test_seq = 5;
    nv_rs_rmapi_restore_runtime_bar1_seq(0x101u, 5u);
    assert(calls == 0 && sleeps == 1);
    assert(!nv_rs_bar1_op_locks[0].locked);
    assert(nv_rs_modeset_bar1_revoke_rwsem.readers == 0);
    return 0;
}
"""


class AerRuntimeRestoreRetryTests(unittest.TestCase):
    def test_restore_runtime_bar1_seq_yields_locks_on_ebusy_and_stops_on_seq_bump(self) -> None:
        src_text = "\n".join((
            FIXTURE,
            extract_function("kernel-open/nvidia/rmapi_node.c", "void", "nv_rs_rmapi_restore_runtime_bar1_seq"),
            CHECKS,
        ))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "aer_runtime_restore_retry.c"
            binary = Path(tmp) / "aer_runtime_restore_retry"
            src.write_text(src_text)
            subprocess.run(
                [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(binary)],
                check=True,
            )
            subprocess.run([str(binary)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
