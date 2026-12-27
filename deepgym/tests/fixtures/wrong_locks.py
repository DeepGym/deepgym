"""Wrong versions of serialize and concurrent_tee of more-itertools, whose threads share a lock.
A test runs this file in the names of more_itertools.more and puts one version in place."""

from threading import Lock

# Each of these is a serialize.__next__. The right one holds the lock while it takes an item.


def no_lock(self):
    return next(self._iterator)


def a_lock_per_call(self):
    with Lock():
        return next(self._iterator)


def gives_the_lock_back_at_once(self):
    with self._lock:
        pass
    return next(self._iterator)


def does_not_wait(self):
    free = self._lock.acquire(blocking=False)
    try:
        return next(self._iterator)
    finally:
        if free:
            self._lock.release()


# Each of these fills in the link that a thread of the tee has found empty. The right one looks
# again under the lock, since another thread may have filled it in.


def tee_no_lock(self, link):
    link[0], link[1] = next(self.iterator), [None, None]


def tee_a_lock_per_call(self, link):
    with Lock():
        if link[1] is None:
            link[0], link[1] = next(self.iterator), [None, None]


def tee_does_not_look_again(self, link):
    with self.lock:
        link[0], link[1] = next(self.iterator), [None, None]


def tee_ready_before_the_item(self, link):
    with self.lock:
        if link[1] is None:
            link[1] = [None, None]
            link[0] = next(self.iterator)


def put_in_place(name, module):
    """Make the version called *name* the one that *module*, more_itertools.more, runs."""
    version = globals()[name]

    def fetch(self):
        link = self.link
        if link[1] is None:
            version(self, link)
        item, self.link = link
        return item

    if name.startswith('tee_'):
        module._concurrent_tee.__next__ = fetch
    else:
        module.serialize.__next__ = version
