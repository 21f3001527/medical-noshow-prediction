from pathlib import Path
import shutil
import kagglehub


class DataIngestion:
    """
    Downloads the Medical Appointment No-Show dataset from Kaggle
    and stores it in the project's data/raw directory.
    """

    def __init__(self):
        self.raw_data_dir = Path("data/raw")
        self.dataset_name = "joniarroba/noshowappointments"
        self.output_file = self.raw_data_dir / "noshow_appointments.csv"

    def download_dataset(self) -> Path:
        """
        Downloads the dataset if it does not already exist.

        Returns:
            Path: Path to the downloaded CSV file.
        """

        # Create data/raw directory if it doesn't exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

        # Skip download if dataset already exists
        if self.output_file.exists():
            print(f"Dataset already exists at: {self.output_file}")
            return self.output_file

        try:
            # Download dataset from Kaggle
            download_path = Path(
                kagglehub.dataset_download(self.dataset_name)
            )

            # Locate CSV file
            csv_files = list(download_path.glob("*.csv"))

            if not csv_files:
                raise FileNotFoundError(
                    "No CSV file found in downloaded dataset."
                )

            # Copy CSV into project directory
            shutil.copy(csv_files[0], self.output_file)

            print(f"Dataset downloaded successfully.")
            print(f"Saved to: {self.output_file}")

            return self.output_file

        except Exception as e:
            raise RuntimeError(f"Data ingestion failed: {e}") from e


if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.download_dataset()