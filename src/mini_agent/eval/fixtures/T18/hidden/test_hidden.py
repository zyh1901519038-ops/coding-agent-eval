import pytest
from batch_logger import BatchLogger
from sink import ListSink


def test_close_flushes_pending_records():
    sink = ListSink()
    logger = BatchLogger(sink, batch_size=10)
    logger.log("a")
    logger.log("b")
    logger.close()
    assert sink.records == ["a", "b"]


def test_flush_writes_each_record_once():
    sink = ListSink()
    logger = BatchLogger(sink, batch_size=10)
    logger.log("a")
    logger.flush()
    logger.flush()
    assert sink.records == ["a"]


def test_auto_flush_then_close_does_not_duplicate():
    sink = ListSink()
    logger = BatchLogger(sink, batch_size=2)
    logger.log("a")
    logger.log("b")
    logger.log("c")
    logger.close()
    assert sink.records == ["a", "b", "c"]


def test_log_after_close_raises():
    sink = ListSink()
    logger = BatchLogger(sink)
    logger.close()
    with pytest.raises(RuntimeError):
        logger.log("late")
