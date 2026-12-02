# Container

Registrations are lazy. Singletons are constructed once; transient services are
constructed on every resolve. Missing names and dependency cycles raise
ContainerError.
