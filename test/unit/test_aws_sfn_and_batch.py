import pytest

from metaflow.plugins.aws.batch.batch_client import (
    BatchJob,
    BatchJobException,
    RunningJob,
)
from metaflow.plugins.aws.step_functions.step_functions import (
    StepFunctions,
    StepFunctionsException,
)


def test_distributed_map_result_writer_validates_and_splits():
    with pytest.raises(StepFunctionsException):
        StepFunctions._distributed_map_result_writer(None)

    with pytest.raises(StepFunctionsException):
        StepFunctions._distributed_map_result_writer("")

    assert StepFunctions._distributed_map_result_writer(
        "s3://my-bucket/some/prefix"
    ) == ("my-bucket", "some/prefix")
    assert StepFunctions._distributed_map_result_writer("my-bucket") == (
        "my-bucket",
        "",
    )


def _make_fargate_batch_job(mocker):
    client = mocker.Mock()
    client.describe_job_queues.return_value = {
        "jobQueues": [
            {"computeEnvironmentOrder": [{"order": 1, "computeEnvironment": "ce-arn"}]}
        ]
    }
    client.describe_compute_environments.return_value = {
        "computeEnvironments": [{"computeResources": {"type": "FARGATE"}}]
    }
    client.describe_job_definitions.return_value = {"jobDefinitions": []}
    client.register_job_definition.return_value = {"jobDefinitionArn": "jd-arn"}
    job = BatchJob(client)
    job.num_parallel = None
    return job, client


def _register_kwargs(**overrides):
    defaults = dict(
        image="python:3.9",
        job_role="role-arn",
        job_queue="test-queue",
        execution_role="exec-role-arn",
        shared_memory=None,
        max_swap=None,
        swappiness=None,
        inferentia=None,
        efa=None,
        memory=2048,
        host_volumes=None,
        efs_volumes=None,
        use_tmpfs=False,
        tmpfs_tempdir=None,
        tmpfs_size=None,
        tmpfs_path="/tmp",
        num_parallel=0,
        ephemeral_storage=None,
        log_driver=None,
        log_options=None,
        privileged=False,
    )
    defaults.update(overrides)
    return defaults


def test_fargate_inferentia_initializes_linux_parameters(mocker):
    job, client = _make_fargate_batch_job(mocker)

    arn = job._register_job_definition(**_register_kwargs(inferentia=1))

    assert arn == "jd-arn"
    jd = client.register_job_definition.call_args[1]
    assert jd["containerProperties"]["linuxParameters"]["devices"] == [
        {
            "containerPath": "/dev/neuron0",
            "hostPath": "/dev/neuron0",
            "permissions": ["READ", "WRITE"],
        }
    ]


def test_fargate_tmpfs_size_without_use_tmpfs_raises_batch_job_exception(mocker):
    job, client = _make_fargate_batch_job(mocker)

    with pytest.raises(BatchJobException):
        job._register_job_definition(
            **_register_kwargs(use_tmpfs=False, tmpfs_size=1024)
        )
    client.register_job_definition.assert_not_called()


def test_running_job_update_sleeps_while_waiting_for_data(mocker):
    job = RunningJob("job-123", mocker.Mock())
    calls = {"count": 0}

    def fake_update():
        calls["count"] += 1
        if calls["count"] == 3:
            job._apply({"jobId": "job-123", "status": "RUNNING"})

    mocker.patch.object(job, "_update", side_effect=fake_update)
    sleep = mocker.patch("metaflow.plugins.aws.batch.batch_client.time.sleep")

    job.update()

    assert job._data == {"jobId": "job-123", "status": "RUNNING"}
    assert sleep.call_count == 2
    assert [c[0][0] for c in sleep.call_args_list] == [0.1, 0.1]
