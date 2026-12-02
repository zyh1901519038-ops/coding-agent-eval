from task_queue import TaskQueue


def test_cancel_then_re_push_same_name_is_alive():
    queue = TaskQueue()
    queue.push("job", priority=1)
    queue.cancel("job")
    queue.push("job", priority=1)
    assert queue.pop(now=0) == "job"


def test_future_task_is_not_returned_early():
    queue = TaskQueue()
    queue.push("later", priority=1, available_at=10)
    assert queue.pop(now=0) is None
    assert queue.pop(now=10) == "later"


def test_future_high_priority_does_not_block_available_low_priority():
    queue = TaskQueue()
    queue.push("urgent", priority=10, available_at=50)
    queue.push("normal", priority=1, available_at=0)
    assert queue.pop(now=0) == "normal"
    assert queue.pop(now=50) == "urgent"


def test_cancel_removes_only_the_pending_instance():
    queue = TaskQueue()
    queue.push("a", priority=5)
    queue.push("b", priority=1)
    queue.push("a", priority=2)
    queue.cancel("a")
    assert queue.pop(now=0) == "b"
    queue.push("a", priority=1)
    assert queue.pop(now=0) == "a"
