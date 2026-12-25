from alembic import context

from backend.app.config.settings import get_settings
from backend.app.database.models import Base
from backend.app.database.session import build_engine

url = get_settings().sqlalchemy_url
options = {
    "target_metadata": Base.metadata,
    "compare_type": True,
    "render_as_batch": url.startswith("sqlite"),
}

if context.is_offline_mode():
    context.configure(url=url, literal_binds=True, **options)
    with context.begin_transaction():
        context.run_migrations()
else:
    with build_engine(url).connect() as connection:
        context.configure(connection=connection, **options)
        with context.begin_transaction():
            context.run_migrations()
