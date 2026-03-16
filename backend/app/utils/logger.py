import sys
from loguru import logger
from app.config import settings


def setup_logging():
    logger.remove()  # Remove default handler
    logger.add(
        sys.stdout,
        level=settings.log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
        colorize=True,
    )
    logger.add(
        "logs/app.log",
        level=settings.log_level,
        rotation="10 MB",
        retention="7 days",
        compression="zip",
    )
    logger.info("Logging initialized")
