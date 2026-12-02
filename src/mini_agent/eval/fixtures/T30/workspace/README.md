# Task queue

Higher priority first; same priority is FIFO. A task is only eligible once
`now >= available_at`. Cancelling removes the pending task, not every future
task with that name.
