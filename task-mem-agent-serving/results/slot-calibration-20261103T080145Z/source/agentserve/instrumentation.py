"""Process-local timing wrappers. Never log prompts, tool arguments, or credentials."""
from __future__ import annotations

import functools
import time

from .common import append_jsonl, epoch


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def wrap_completion(original, *, log_path, instance_id, domain, agent_model, user_model):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        model = kwargs.get('model', args[0] if args else None)
        role = 'agent' if model == agent_model else 'user' if model == user_model else 'other'
        start_epoch, start = epoch(), time.perf_counter()
        record = {'task_instance_id': instance_id, 'domain': domain, 'model': model,
                  'caller': role, 'started_epoch': start_epoch, 'status': 'error'}
        try:
            response = original(*args, **kwargs)
            usage = _field(response, 'usage')
            choices = _field(response, 'choices', []) or []
            choice = choices[0] if choices else None
            message = _field(choice, 'message')
            record.update(status='ok', finish_reason=_field(choice, 'finish_reason'),
                          prompt_tokens=_field(usage, 'prompt_tokens'),
                          completion_tokens=_field(usage, 'completion_tokens'),
                          reasoning_tokens=_field(_field(usage, 'completion_tokens_details'), 'reasoning_tokens'),
                          reasoning_chars=len(_field(message, 'reasoning_content', '') or ''),
                          tool_call_count=len(_field(message, 'tool_calls', []) or []))
            return response
        except BaseException as exc:
            record['error_type'] = type(exc).__name__
            raise
        finally:
            record.update(finished_epoch=epoch(), wall_s=time.perf_counter()-start)
            append_jsonl(log_path, record)
    return wrapped


def wrap_tool_response(original, *, log_path, instance_id, domain, delay_s):
    @functools.wraps(original)
    def wrapped(self, message):
        requestor = str(getattr(message, 'requestor', '')).lower()
        replaying = bool(getattr(self, '_agentserve_replaying', False))
        is_agent = requestor in ('assistant', 'agent') and not replaying
        start_epoch, start = epoch(), time.perf_counter()
        record = {'task_instance_id': instance_id, 'domain': domain,
                  'tool_name': str(getattr(message, 'name', 'unknown')),
                  'tool_call_id': getattr(message, 'id', None), 'requestor': requestor,
                  'phase': 'state_replay' if replaying else 'execution',
                  'started_epoch': start_epoch, 'controlled_delay_s': delay_s if is_agent else 0,
                  'status': 'error', 'tool_error': None}
        try:
            if delay_s and is_agent:
                time.sleep(delay_s)
            response = original(self, message)
            record.update(status='ok', tool_error=bool(getattr(response, 'error', False)))
            return response
        except BaseException as exc:
            record['error_type'] = type(exc).__name__
            raise
        finally:
            if log_path:
                finished = epoch()
                record.update(epoch=finished, finished_epoch=finished,
                              tool_wall_s=round(time.perf_counter()-start, 6))
                append_jsonl(log_path, record)
    return wrapped


def wrap_state_replay(original):
    """Environment.set_state replays history during setup and evaluation."""
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        existed = hasattr(self, '_agentserve_replaying')
        previous = getattr(self, '_agentserve_replaying', False)
        self._agentserve_replaying = True
        try:
            return original(self, *args, **kwargs)
        finally:
            if existed:
                self._agentserve_replaying = previous
            else:
                del self._agentserve_replaying
    return wrapped
