"""τ²'s own scorer on a made-up conversation: these actions, then this closing text."""

from airline_agents.evals.own_tasks import to_tau2


def simulation(task, actions, text):
    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
    from tau2.data_model.simulation import SimulationRun, TerminationReason
    from tau2.registry import registry

    env = registry.get_env_constructor("airline")()
    messages = [
        AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
        UserMessage(role="user", content="Help"),
    ]
    for i, a in enumerate(actions):
        call = ToolCall(id=f"c{i}", name=a["tool"], arguments=a["args"], requestor="assistant")
        messages.append(AssistantMessage(role="assistant", content=None, tool_calls=[call]))
        result = env.get_response(call)
        assert isinstance(result, ToolMessage)
        messages.append(result)
    messages.append(AssistantMessage(role="assistant", content=text))
    messages.append(UserMessage(role="user", content="###STOP###"))
    return SimulationRun(
        id="s",
        task_id=task.id,
        start_time="2026-12-15T00:00:00",
        end_time="2026-12-15T00:01:00",
        duration=60.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=messages,
    )


def reward(spec, actions, text):
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    task = Task.model_validate(to_tau2(spec))
    return evaluate_simulation(
        simulation=simulation(task, actions, text),
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain="airline",
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    ).reward
