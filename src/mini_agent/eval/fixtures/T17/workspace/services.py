"""Example services used by the container tests."""


class Database:
    def __init__(self, dsn):
        self.dsn = dsn


class Repository:
    def __init__(self, database):
        self.database = database


class Service:
    def __init__(self, repository):
        self.repository = repository


def make_database(dsn="sqlite://"):
    return Database(dsn)


def make_repository(database):
    return Repository(database)


def make_service(repository):
    return Service(repository)
