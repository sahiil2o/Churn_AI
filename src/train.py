from data_utils import load_data, clean_data, save_category_levels, save_example_input
from model_utils import train_model


def main() -> None:
    df = load_data()
    df = clean_data(df)

    save_category_levels(df)
    save_example_input(df)

    _ = train_model(df)
    print("Training complete. Artifacts saved in ./artifacts")


if __name__ == "__main__":
    main()
