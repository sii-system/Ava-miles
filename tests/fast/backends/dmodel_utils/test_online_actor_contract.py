from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from miles.ray import placement_group


@pytest.mark.asyncio
@pytest.mark.parametrize("versions", [["2"], ["2", 2, "2"], ["2", "1", "2"]])
async def test_publication_requires_every_rollout_engine_to_acknowledge(monkeypatch, versions):
    controller = SimpleNamespace(end_update_weights=AsyncMock())

    async def read_version(version):
        controller.end_update_weights.assert_awaited_once()
        return version

    engines = [
        SimpleNamespace(get_weight_version=AsyncMock(side_effect=partial(read_version, version)))
        for version in versions
    ]
    info = SimpleNamespace(rollout_engines=engines, snapshot_cell_id_to_hashes={})
    controller.start_update_weights = AsyncMock(return_value=info)
    trainer = SimpleNamespace(update_weights=AsyncMock(return_value=2))
    executor = SimpleNamespace(set_weight_version=AsyncMock())
    monkeypatch.setattr(placement_group, "is_event_logger_initialized", lambda: False)
    args = SimpleNamespace(ci_ft_test_actions=None, ci_ft_test_actions_path=None)

    if "1" in versions:
        with pytest.raises(RuntimeError, match="Inference engine weight_version mismatch"):
            await placement_group.update_weights(args, trainer, executor, controller)
        executor.set_weight_version.assert_not_awaited()
    else:
        await placement_group.update_weights(args, trainer, executor, controller)
        executor.set_weight_version.assert_awaited_once_with(2, trainer_model_id=None)
    trainer.update_weights.assert_awaited_once_with(info=info, rollout_id=None)
    for engine in engines:
        engine.get_weight_version.assert_awaited_once_with()
