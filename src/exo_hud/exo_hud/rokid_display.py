"""CustomView schema follows local official CONSTANT.kt / UpdateViewJson.kt."""
import asyncio
import json
import logging
import time

LOG = logging.getLogger(__name__)
IDS = ('tv_header', 'tv_state', 'tv_prompt', 'tv_sensors', 'tv_safety')
DEFAULT_MAC = 'AC:86:D1:54:A4:A9'
DEFAULT_UUID = '6f09b1e1-446d-4fa7-b0f1-1e7e122f6c2d'


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def view_fields(state):
    return dict(zip(IDS, state.format_hud_lines()))


def build_open_custom_view(state):
    return compact({'type': 'LinearLayout', 'props': {
        'id': 'root', 'layout_width': 'match_parent', 'layout_height': 'match_parent',
        'orientation': 'vertical', 'backgroundColor': '#FF000000'},
        'children': [{'type': 'TextView', 'props': {
            'id': key, 'layout_width': 'wrap_content', 'layout_height': 'wrap_content',
            'text': value, 'textSize': '16sp' if key == 'tv_prompt' else '12sp',
            'textColor': '#FF00FF00'}} for key, value in view_fields(state).items()]})


def build_update_custom_view(previous, current):
    """Return None for no diff: official validator rejects an empty array."""
    changes = [{'action': 'update', 'id': key, 'props': {'text': value}}
               for key, value in current.items() if previous.get(key) != value]
    return compact(changes) if changes else None


class RokidHudDisplay:
    def __init__(self, *, client=None, mode='custom_view', mac=DEFAULT_MAC,
                 uuid=DEFAULT_UUID, ble=None, transport='socket', channel=3,
                 min_update_interval_s=0.5, reconnect_backoff_s=2.0,
                 timeout_s=5.0, play_tts=True, clock=time.monotonic):
        if mode not in ('custom_view', 'toast'):
            raise ValueError('mode must be custom_view or toast')
        if min_update_interval_s < 0 or reconnect_backoff_s < 0 or timeout_s <= 0:
            raise ValueError('invalid timing options')
        self.client, self.mode = client, mode
        self.mac, self.uuid, self.ble = mac, uuid, ble
        self.transport, self.channel = transport, channel
        self.min_update_interval_s = min_update_interval_s
        self.backoff, self.timeout, self.play_tts = reconnect_backoff_s, timeout_s, play_tts
        self.clock = clock
        self.stats = dict(updates_sent=0, toasts_sent=0, errors=0, connected=False)
        self._previous = {}
        self._opened = False
        self._fallback = False
        self._last_update = float('-inf')
        self._last_prompt = None
        self._last_recording: bool | None = None
        self._retry_at = 0.0
        self._connect_task = None
        self._lock = asyncio.Lock()

    async def _call(self, awaitable):
        return await asyncio.wait_for(awaitable, self.timeout)

    def _error(self, exc):
        self.stats['errors'] += 1
        LOG.warning('Rokid HUD: %s', exc)

    async def _connect(self):
        try:
            if self.client is None:
                from rokid_rpi_bt import RokidGlassesClient
                self.client = RokidGlassesClient(request_timeout=self.timeout)
            if not self.client.is_connected:
                if self.ble:
                    await self._call(self.client.connect_via_ble(self.ble, transport_mode=self.transport, channel=self.channel))
                else:
                    await self._call(self.client.connect_direct(self.mac, self.uuid, transport_mode=self.transport, channel=self.channel))
            self.stats['connected'] = True
            self._opened = self._fallback = False
            self._previous = {}
            self._last_prompt = None
        except Exception as exc:
            self._error(exc)
            self.stats['connected'] = False
            if self.client is not None:
                try:
                    await self._call(self.client.disconnect())
                except Exception as cleanup_error:
                    LOG.debug('Rokid cleanup: %s', cleanup_error)
            self._retry_at = self.clock() + self.backoff

    async def ensure_connected(self, *, wait=False):
        if self.client is not None and self.client.is_connected:
            self.stats['connected'] = True
            return True
        self.stats['connected'] = False
        if self._connect_task is None or self._connect_task.done():
            if self.clock() < self._retry_at:
                return False
            self._connect_task = asyncio.create_task(self._connect())
        if wait:
            await self._connect_task
        return self.stats['connected']

    async def update(self, state):
        async with self._lock:
            if not await self.ensure_connected():
                return
            try:
                now = self.clock()
                current = view_fields(state)
                prompt = (state.mode, state.gate_state, state.alert_level, state.prompt_title, state.prompt_text, state.speak_tts)
                changed_prompt = prompt != self._last_prompt
                emergency = state.mode in ('ESTOP', 'FAULT') or state.alert_level == 'CRITICAL'
                recording_changed = (self._last_recording is not None and
                                     state.recording != self._last_recording)
                fallback_started = False
                if self.mode == 'custom_view' and not self._fallback:
                    try:
                        if not self._opened:
                            await self._call(self.client.open_custom_view(build_open_custom_view(state)))
                            self._opened = True
                            self._previous = current
                            self._last_update = now
                            self.stats['updates_sent'] += 1
                        elif (recording_changed or emergency or
                              now - self._last_update >= self.min_update_interval_s):
                            payload = build_update_custom_view(self._previous, current)
                            if payload:
                                await self._call(self.client.update_custom_view(payload))
                                self._previous = current
                                self._last_update = now
                                self.stats['updates_sent'] += 1
                    except Exception as exc:
                        self._error(exc)
                        self._fallback = True
                        fallback_started = True
                if recording_changed and not emergency:
                    if state.recording:
                        message = '开始采集 / REC STARTED'
                        if state.recording_trial_id:
                            message += f' · {state.recording_trial_id}'
                    else:
                        message = (f'停止采集 / REC STOPPED · {state.recording_frames} frames'
                                   f' · {state.format_recording_duration()}')
                    await self._call(self.client.send_toast(message, play_tts=self.play_tts))
                    self.stats['toasts_sent'] += 1
                elif (changed_prompt or fallback_started) and (self.mode == 'toast' or self._fallback or emergency or state.speak_tts):
                    await self._call(self.client.send_toast(state.format_toast_message(), play_tts=self.play_tts and (state.speak_tts or emergency)))
                    self.stats['toasts_sent'] += 1
                self._last_prompt = prompt
                self._last_recording = state.recording
                self.stats['connected'] = bool(self.client.is_connected)
            except Exception as exc:
                self._error(exc)
                self.stats['connected'] = False
                self._opened = False
                self._retry_at = self.clock() + self.backoff
                try:
                    await self._call(self.client.disconnect())
                except Exception:
                    pass

    async def close(self):
        if self._connect_task and not self._connect_task.done():
            self._connect_task.cancel()
            await asyncio.gather(self._connect_task, return_exceptions=True)
        if self.client:
            try:
                await self._call(self.client.disconnect())
            except Exception as exc:
                self._error(exc)
        self.stats['connected'] = False
