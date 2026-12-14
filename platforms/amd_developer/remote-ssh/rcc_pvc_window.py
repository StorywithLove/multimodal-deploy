#!/usr/bin/env python3
"""One-time Radeon Cloud PVC-only launch window, 2026-11-03 Beijing time."""
import datetime as dt
import fcntl
import http.cookiejar
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path('/opt/rcc-probe')
MONITOR = Path('/data/lcx/codex/radeon-monitor')
STATE = ROOT / 'pvc-window-20261103-state.json'
LOG = ROOT / 'pvc-window-20261103-events.jsonl'
BEIJING = dt.timezone(dt.timedelta(hours=8))

spec = importlib.util.spec_from_file_location('radeon_monitor', MONITOR / 'radeon_monitor.py')
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


def event(kind, **data):
    row = {'at': dt.datetime.now(dt.timezone.utc).isoformat(), 'kind': kind, **data}
    with LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def save(state):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state), encoding='utf-8')
    os.replace(tmp, STATE)


def rcc(*args):
    auth = json.loads((ROOT / 'auth/config.json').read_text())
    env = os.environ.copy()
    env['RCC_TOKEN'] = auth['token']
    env['RCC_URL'] = auth['base_url']
    result = subprocess.run([str(ROOT / 'venv/bin/rcc'), *args, '--json'],
                            env=env, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError('rcc_' + '_'.join(args[:2]) + '_failed')
    payload = json.loads(result.stdout)
    return payload.get('data', payload)


def browser_get(path):
    jar = http.cookiejar.MozillaCookieJar(str(MONITOR / 'session.cookies'))
    jar.load(ignore_discard=True, ignore_expires=False)
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    with opener.open(monitor.BASE + path, timeout=20) as response:
        return json.load(response)


def web_read(path):
    # Share the monitor's lock so a scheduled session renewal cannot race us.
    with (MONITOR / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return browser_get(path)
        except urllib.error.HTTPError as exc:
            if exc.code != 401:
                raise
            problem = monitor.renew()
            if problem:
                raise RuntimeError(problem)
            return browser_get(path)


def slot(now):
    local = now.astimezone(BEIJING)
    if local.date() != dt.date(2026, 11, 3) or not 7 <= local.hour < 10:
        return None
    return local.strftime('%Y-%m-%d %H:') + f'{local.minute // 10 * 10:02d}'


def check_account():
    summary = rcc('status')
    account = summary.get('account') or {}
    browser = web_read('/api/me')
    left = str(account.get('email') or '').strip().casefold()
    right = str(browser.get('email') or '').strip().casefold()
    if not left or left != right:
        raise RuntimeError('account_mismatch_or_unknown')


def pool_status():
    data = web_read('/api/pools/status')
    option = next(o for p in data['pools'] if p['pool_id'] == 'one-click'
                  for o in p['options'] if o['resource_template'] == 'resource-16c55g1u')
    if data.get('stale') is not False:
        raise RuntimeError('pool_data_stale')
    count = option.get('fit_count')
    state = option.get('state')
    if state not in ('available', 'tight', 'full') or not isinstance(count, int) or isinstance(count, bool):
        raise RuntimeError('pool_data_invalid')
    return state, count


def delete_owned(state, current, reason):
    job = current.get('launch_job_id')
    if not job or job != state.get('launch_job_id'):
        state['halt'] = 'cleanup_ownership_unconfirmed'
        save(state)
        event('halt', reason=state['halt'])
        return
    cli_current = rcc('instance', 'status')
    if cli_current.get('instance_id') != state['owned']:
        state['halt'] = 'instance_identity_changed'
        save(state)
        event('halt', reason=state['halt'])
        return
    rcc('instance', 'delete', '--yes')
    event('deleted', instance_id=state['owned'], reason=reason)
    state.pop('owned', None)
    state.pop('launch_job_id', None)
    save(state)


def inspect_owned(state, seconds):
    """Track our accepted request; never delete an instance with uncertain ownership."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        current = web_read('/api/notebook/status')
        status = current.get('status')
        instance_id = current.get('instance_id')
        if status == 'not_found':
            # An accepted request may not appear immediately; recheck on the next run.
            event('owned_not_found', instance_id=state['owned'])
            return
        if instance_id != state['owned']:
            state['halt'] = 'instance_identity_changed'
            save(state)
            event('halt', reason=state['halt'])
            return
        job = current.get('launch_job_id')
        if state.get('launch_job_id') and job != state['launch_job_id']:
            state['halt'] = 'launch_identity_changed_or_unknown'
            save(state)
            event('halt', reason=state['halt'])
            return
        if job and not state.get('launch_job_id'):
            state['launch_job_id'] = job
            save(state)
        if current.get('ready') is True:
            pvc = current.get('persistent_available')
            if pvc is True:
                state['held'] = state['owned']
                save(state)
                event('held', instance_id=state['owned'], persistent_available=True)
                return
            if pvc is False:
                # The user requested PVC only. Delete only the newly submitted job,
                # after matching both the instance and launch job identifiers.
                delete_owned(state, current, 'nonpersistent')
                return
        if status in ('failed', 'error'):
            delete_owned(state, current, 'launch_failed')
            return
        time.sleep(10)
    event('pending', instance_id=state['owned'], reason='not_ready_or_pvc_unverified')


def main():
    local_now = dt.datetime.now(BEIJING)
    current_slot = slot(local_now)
    if current_slot is None:
        return
    with (ROOT / 'probe.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        if state.get('last_slot') == current_slot:
            return
        state['last_slot'] = current_slot
        save(state)
        if state.get('held'):
            event('skipped', slot=current_slot, reason='already_held')
            return
        if state.get('halt') or state.get('intent'):
            event('skipped', slot=current_slot, reason=state.get('halt', 'uncertain_create'))
            return
        check_account()
        if state.get('owned'):
            current = web_read('/api/notebook/status')
            if current.get('status') == 'not_found':
                state.pop('owned', None)
                state.pop('launch_job_id', None)
                save(state)
                event('owned_released')
            else:
                inspect_owned(state, 420)
                return
        existing = rcc('instance', 'status')
        browser = web_read('/api/notebook/status')
        if existing.get('status') != 'not_found' or browser.get('status') != 'not_found':
            event('skipped', slot=current_slot, reason='existing_or_unconfirmed_instance')
            return
        status, count = pool_status()
        event('pool', slot=current_slot, status=status, fit_count=count)
        if status not in ('available', 'tight') or count <= 0:
            return
        key = 'oci-pvc-window-' + uuid.uuid4().hex
        state['intent'] = key
        save(state)
        try:
            result = rcc('instance', 'create', '--env', 'production-1', '--pod-type',
                         'one-click', '--resource-template', 'resource-16c55g1u',
                         '--use-pvc', '--no-wait', '--idempotency-key', key)
        except Exception as exc:
            state['halt'] = 'create_result_uncertain'
            save(state)
            event('halt', reason=state['halt'], error=type(exc).__name__)
            return
        instance_id = result.get('instance_id')
        if not instance_id:
            state['halt'] = 'create_response_without_instance_id'
            save(state)
            event('halt', reason=state['halt'])
            return
        state['owned'] = instance_id
        state.pop('intent', None)
        if result.get('launch_job_id'):
            state['launch_job_id'] = result['launch_job_id']
        save(state)
        event('submitted', slot=current_slot, instance_id=instance_id, use_pvc=True)
        inspect_owned(state, 420)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        event('error', error=type(exc).__name__, reason=str(exc)[:160])
        raise SystemExit(1)
