import json
import time


class Task:
    def __init__(self, instance_id):
        self.instance_id = instance_id


class FunctionTool:
    """Mimics google.adk FunctionTool: a name plus the wrapped function in .func."""

    def __init__(self, func):
        self.func = func
        self.name = func.__name__


class SwegemmaContext:
    def __init__(self, instance_id, max_tool_calls=28, async_tools=False):
        self.task = Task(instance_id)
        self.max_tool_calls = max_tool_calls
        self.tool_calls_used = 0
        self.patch_submitted = False
        self.submitted_patch = None
        self.agent_start_time = time.time()
        self.workspace_diff = ""
        self.async_tools = async_tools

    def _gated(self, count=True):
        if count:
            if self.tool_calls_used >= self.max_tool_calls:
                return json.dumps({"status": "error", "error_type": "BudgetExhausted"})
            self.tool_calls_used += 1
        return None

    def create_tools(self):
        ctx = self

        def run_command(command: str) -> str:
            err = ctx._gated()
            return err or json.dumps({"status": "ok", "stdout": command, "exit_code": 0})

        def get_status() -> str:
            ctx._gated(count=False)
            return json.dumps({"status": "ok", "tool_calls_used": ctx.tool_calls_used,
                               "tool_calls_remaining": ctx.max_tool_calls - ctx.tool_calls_used})

        def submit_patch() -> str:
            ctx._gated(count=False)
            ctx.submitted_patch = ctx.workspace_diff
            ctx.patch_submitted = True
            return json.dumps({"status": "ok", "patch_size": len(ctx.workspace_diff), "files_changed": 1})

        if self.async_tools:
            async def run_command_async(command: str) -> str:
                return run_command(command)
            run_command_async.__name__ = "run_command"

            async def submit_patch_async() -> str:
                return submit_patch()
            submit_patch_async.__name__ = "submit_patch"
            return [FunctionTool(run_command_async), FunctionTool(get_status), FunctionTool(submit_patch_async)]
        return [FunctionTool(run_command), get_status, FunctionTool(submit_patch)]
