"""Repository layer: all SQLAlchemy queries live here.

Services depend on repositories, never on ``db.session`` directly, so
query logic is defined once and swappable in tests.
"""
