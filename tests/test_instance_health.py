"""Down ComfyUI instances get no work, lower capacity, and are announced."""

import asyncio
import socket
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stp_server.comfy_client import Comfy, SingleComfy, is_unreachable_error
from stp_server.manage.instances import InstanceMonitor
from stp_server.manage.manager import Manager, instances_down_summary


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestAcquireSkipsDownInstances(unittest.IsolatedAsyncioTestCase):
    async def test_second_job_waits_for_healthy_instance_instead_of_dead_one(self):
        comfy = Comfy(["127.0.0.1:8188", "127.0.0.1:8189"])
        live, dead = comfy.instances
        comfy.set_healthy(dead, False)

        async with comfy.acquire() as first:
            self.assertIs(first, live)
            second = asyncio.create_task(self._lease(comfy))
            await asyncio.sleep(0.05)
            # The only free instance is down: the job waits rather than fail there.
            self.assertFalse(second.done())
        self.assertIs(await asyncio.wait_for(second, 1), live)

    async def test_waiting_job_takes_instance_that_comes_back(self):
        comfy = Comfy(["127.0.0.1:8188", "127.0.0.1:8189"])
        live, dead = comfy.instances
        comfy.set_healthy(dead, False)
        self.assertEqual(comfy.capacity, 1)

        async with comfy.acquire():
            second = asyncio.create_task(self._lease(comfy))
            await asyncio.sleep(0.05)
            comfy.set_healthy(dead, True)
            self.assertIs(await asyncio.wait_for(second, 1), dead)
        self.assertEqual(comfy.capacity, 2)

    async def test_all_down_still_hands_out_an_instance(self):
        comfy = Comfy(["127.0.0.1:8188", "127.0.0.1:8189"])
        for inst in comfy.instances:
            comfy.set_healthy(inst, False)
        self.assertEqual(comfy.capacity, 0)
        self.assertIn(await asyncio.wait_for(self._lease(comfy), 1), comfy.instances)

    async def test_mark_unreachable_routes_around_and_asks_for_a_poll(self):
        comfy = Comfy(["127.0.0.1:8188", "127.0.0.1:8189"])
        polls = []
        comfy.on_unreachable = lambda: polls.append(1)
        comfy.mark_unreachable(comfy.instances[0])
        self.assertEqual(polls, [1])
        self.assertIs(await self._lease(comfy), comfy.instances[1])

    @staticmethod
    async def _lease(comfy):
        async with comfy.acquire() as inst:
            return inst


class TestUnreachableError(unittest.IsolatedAsyncioTestCase):
    async def test_refused_connection_names_that_instance_only(self):
        addr = f"127.0.0.1:{_free_port()}"
        inst = SingleComfy(addr)
        try:
            with self.assertRaises(Exception) as caught:
                await inst.get_object_info()
        finally:
            await inst._session.close()
        self.assertTrue(is_unreachable_error(caught.exception, addr))
        self.assertFalse(is_unreachable_error(caught.exception, "127.0.0.1:1"))
        self.assertFalse(is_unreachable_error(RuntimeError("HTTP 500"), addr))


class TestUnreachableAddressForms(unittest.IsolatedAsyncioTestCase):
    async def test_hostname_and_ipv6_addresses_match_their_own_failures(self):
        port = _free_port()
        for addr in (f"LocalHost:{port}", f"[::1]:{port}"):
            inst = SingleComfy(addr)
            try:
                with self.assertRaises(Exception) as caught:
                    await inst.get_object_info()
            finally:
                await inst._session.close()
            self.assertTrue(is_unreachable_error(caught.exception, addr), addr)


class TestStaleProbeKeepsJobVerdict(unittest.IsolatedAsyncioTestCase):
    async def test_probe_started_before_a_job_failure_does_not_revive_the_worker(self):
        comfy = Comfy(["127.0.0.1:8188"])
        inst = comfy.instances[0]
        monitor = InstanceMonitor(comfy)
        status = monitor._statuses[inst.addr]

        async def slow_ok_probe(addr):
            comfy.mark_unreachable(inst)  # a job fails while this probe is in flight
            status.healthy = True
            return False

        monitor._poll = slow_ok_probe
        await monitor.poll_once()
        self.assertFalse(inst.healthy)

        async def fresh_ok_probe(addr):
            status.healthy = True
            return False

        monitor._poll = fresh_ok_probe
        await monitor.poll_once()
        self.assertTrue(inst.healthy)


class TestDownBannerAndNotices(unittest.IsolatedAsyncioTestCase):
    def test_banner_says_what_is_down_and_what_stimma_does(self):
        one = {"total": 2, "healthy": 1, "checking": [], "down": ["127.0.0.1:8189"]}
        self.assertEqual(
            instances_down_summary(one),
            "ComfyUI instance 127.0.0.1:8189 is down, so Stimma is running 1 job at a time instead of 2",
        )
        two = {"total": 4, "healthy": 2, "checking": [], "down": ["a:1", "a:2"]}
        self.assertEqual(
            instances_down_summary(two),
            "2 of 4 ComfyUI instances are down, so Stimma is running 2 jobs at a time instead of 4",
        )

    async def test_down_and_recovery_are_announced_once(self):
        provider = SimpleNamespace(push_state=AsyncMock(), push_queue_status=AsyncMock(), notify=AsyncMock())
        manager = object.__new__(Manager)
        manager.provider = provider
        manager._down_addrs = set()
        summaries = iter([
            {"total": 2, "healthy": 1, "checking": [], "down": ["127.0.0.1:8189"]},
            {"total": 2, "healthy": 1, "checking": [], "down": ["127.0.0.1:8189"]},
            {"total": 2, "healthy": 2, "checking": [], "down": []},
        ])
        manager.instances = SimpleNamespace(summary=lambda: next(summaries))

        await manager._on_instances_change()
        await manager._on_instances_change()
        await manager._on_instances_change()

        notes = [c.kwargs for c in provider.notify.await_args_list]
        self.assertEqual([n["id"] for n in notes], ["instance-down:127.0.0.1:8189", "instance-up:127.0.0.1:8189"])
        self.assertEqual(notes[0]["level"], "warning")
        self.assertIn("1 job at a time instead of 2", notes[0]["body"])
        self.assertIn("2 jobs at a time again", notes[1]["body"])
        self.assertEqual(provider.push_queue_status.await_count, 3)


if __name__ == "__main__":
    unittest.main()
