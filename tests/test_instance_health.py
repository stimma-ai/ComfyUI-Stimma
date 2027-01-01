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
        from aiohttp import web

        port = _free_port()
        comfy = Comfy([f"127.0.0.1:{port}"])
        inst = comfy.instances[0]
        fail_mid_probe = True

        async def system_stats(request):
            return web.json_response({"devices": [], "system": {}})

        async def queue(request):
            if fail_mid_probe:
                comfy.mark_unreachable(inst)  # a job fails while this probe is in flight
            return web.json_response({"queue_running": [], "queue_pending": []})

        app = web.Application()
        app.router.add_get("/system_stats", system_stats)
        app.router.add_get("/queue", queue)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        monitor = InstanceMonitor(comfy)
        try:
            await monitor.poll_once()
            self.assertFalse(inst.healthy)
            self.assertEqual(monitor.summary()["healthy"], 0)

            fail_mid_probe = False
            await monitor.poll_once()
            self.assertTrue(inst.healthy)
            self.assertEqual(monitor.summary()["healthy"], 1)
        finally:
            await monitor.stop()
            await runner.cleanup()


    async def test_failure_after_own_probe_but_before_poll_ends_keeps_worker_down(self):
        from aiohttp import web

        ports = [_free_port(), _free_port()]
        comfy = Comfy([f"127.0.0.1:{p}" for p in ports])
        a, b = comfy.instances
        runners = []

        def server(slow_queue):
            async def system_stats(request):
                return web.json_response({"devices": [], "system": {}})

            async def queue(request):
                if slow_queue:
                    await asyncio.sleep(0.3)   # A's probe is done by now
                    comfy.mark_unreachable(a)  # a job then fails on A
                return web.json_response({"queue_running": [], "queue_pending": []})

            app = web.Application()
            app.router.add_get("/system_stats", system_stats)
            app.router.add_get("/queue", queue)
            return app

        for port, slow in zip(ports, (False, True)):
            runner = web.AppRunner(server(slow))
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            runners.append(runner)
        monitor = InstanceMonitor(comfy)
        try:
            await monitor.poll_once()
            self.assertFalse(a.healthy)
            self.assertTrue(b.healthy)
            self.assertEqual(comfy.capacity, 1)
            self.assertEqual(monitor.summary()["down"], [a.addr])
        finally:
            await monitor.stop()
            for runner in runners:
                await runner.cleanup()


class TestSlowIsNotDown(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp import ClientSession, ClientTimeout, web

        self.stalled = False
        self.port = _free_port()

        async def answer(request):
            if self.stalled is True or self.stalled == request.path:
                await asyncio.sleep(5)
            return web.json_response({"devices": [], "system": {}, "queue_running": [], "queue_pending": []})

        app = web.Application()
        app.router.add_get("/system_stats", answer)
        app.router.add_get("/queue", answer)
        self.runner = web.AppRunner(app, shutdown_timeout=0)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        self.comfy = Comfy([f"127.0.0.1:{self.port}"])
        self.inst = self.comfy.instances[0]
        self.monitor = InstanceMonitor(self.comfy)
        self.monitor._session = ClientSession(timeout=ClientTimeout(total=0.1))
        self.changes = []
        self.monitor.on_change(lambda: self.changes.append(self.monitor.summary()["down"]))
        await self.monitor.poll_once()
        self.changes.clear()

    async def asyncTearDown(self):
        await self.monitor.stop()
        await self.runner.cleanup()

    async def test_a_busy_instance_stays_up_and_is_not_announced(self):
        self.stalled = True
        await self.monitor.poll_once()
        await self.monitor.poll_once()
        self.assertTrue(self.inst.healthy)
        self.assertEqual(self.changes, [])

    async def test_an_answer_counts_even_when_its_queue_times_out(self):
        self.stalled = "/queue"
        self.monitor.statuses[0].answered_at -= 61
        await self.monitor.poll_once()
        self.assertTrue(self.inst.healthy)

    async def test_an_instance_that_stays_silent_goes_down(self):
        self.stalled = True
        self.monitor.statuses[0].answered_at -= 61
        await self.monitor.poll_once()
        self.assertFalse(self.inst.healthy)
        self.assertEqual(self.changes, [[self.inst.addr]])

    async def test_a_refused_connection_is_down_at_once(self):
        await self.runner.cleanup()
        await self.monitor.poll_once()
        self.assertFalse(self.inst.healthy)
        self.assertEqual(self.changes, [[self.inst.addr]])

    async def test_a_slow_probe_does_not_revive_an_instance_a_job_could_not_reach(self):
        self.stalled = True
        self.comfy.mark_unreachable(self.inst)
        await self.monitor.poll_once()
        self.assertFalse(self.inst.healthy)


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
