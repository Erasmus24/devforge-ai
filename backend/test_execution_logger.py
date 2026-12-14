
import time

from app.services.execution_logger import (
    start_execution,
    finish_execution,
)


def main():

    print("\n--- DEVFORGE EXECUTION LOGGER ---")

    execution = start_execution("coding")

    # Simulate agent processing.
    time.sleep(1)

    result = finish_execution(
        execution_data=execution,
        success=True,
    )

    print("\n--- EXECUTION RESULT ---")

    print(result)


if __name__ == "__main__":
    main()
