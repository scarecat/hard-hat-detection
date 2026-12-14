"""
    python speech_commands.py
    python speech_commands.py --epochs 20 --batch-size 32
    python speech_commands.py --predict sciezka/do/pliku.wav
"""

import argparse
import json
import os
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

SEED = 1
DATASET_PATH = pathlib.Path("dataset/mini_speech_commands")
MODEL_PATH = "speech_commands_model.keras"
LABELS_PATH = "labels.json"
INPUT_LEN = 16000
SAMPLE_RATE = 16000
AUTOTUNE = tf.data.AUTOTUNE

tf.random.set_seed(SEED)
np.random.seed(SEED)


def prepare_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Nie znaleziono folderu danych: {DATASET_PATH}")
    return DATASET_PATH


def get_commands(data_dir):
    """Zwraca posortowaną listę poleceń (nazwy folderów), niezależną od
    kolejności zwracanej przez system plików."""
    entries = [c.rstrip("/\\") for c in tf.io.gfile.listdir(str(data_dir))]
    commands = sorted(
        c for c in entries
        if c != "README.md" and not c.startswith(".")
        and (pathlib.Path(data_dir) / c).is_dir()
    )
    return np.array(commands)


def save_labels(commands):
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump([str(c) for c in commands], f, ensure_ascii=False)


def load_labels():
    with open(LABELS_PATH, encoding="utf-8") as f:
        return np.array(json.load(f))


def split_files(data_dir):
    filenames = tf.io.gfile.glob(str(data_dir) + "/*/*")
    filenames = tf.random.shuffle(filenames)
    n = len(filenames)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train_files = filenames[:n_train]
    val_files = filenames[n_train:n_train + n_val]
    test_files = filenames[n_train + n_val:]
    print("Liczba wszystkich próbek:", n)
    print("Zbiór treningowy:", len(train_files))
    print("Zbiór walidacyjny:", len(val_files))
    print("Zbiór testowy:", len(test_files))
    return train_files, val_files, test_files


def decode_audio(audio_binary):
    # desired_channels=1 -> pliki stereo są sprowadzane do mono
    audio, _ = tf.audio.decode_wav(contents=audio_binary, desired_channels=1)
    return tf.squeeze(audio, axis=-1)  # usuń kanały


def get_label(file_path):
    parts = tf.strings.split(input=file_path, sep=os.path.sep)
    return parts[-2]


def get_waveform_and_label(file_path):
    label = get_label(file_path)
    audio_binary = tf.io.read_file(file_path)
    waveform = decode_audio(audio_binary)
    return waveform, label


def get_spectrogram(waveform):
    waveform = waveform[:INPUT_LEN]
    zero_padding = tf.zeros([INPUT_LEN] - tf.shape(waveform), dtype=tf.float32)
    waveform = tf.cast(waveform, dtype=tf.float32)
    equal_length = tf.concat([waveform, zero_padding], 0)

    # STFT -> moduł (wielkość) -> dodanie osi kanałów
    spectrogram = tf.signal.stft(equal_length, frame_length=255, frame_step=128)
    spectrogram = tf.abs(spectrogram)
    return spectrogram[..., tf.newaxis]


def make_preprocess_fn(commands):
    commands_tf = tf.constant(commands)

    def get_spectrogram_and_label_id(audio, label):
        spectrogram = get_spectrogram(audio)
        label_id = tf.argmax(tf.cast(label == commands_tf, tf.int32))
        return spectrogram, label_id

    return get_spectrogram_and_label_id


def preprocess_dataset(files, commands):
    files_ds = tf.data.Dataset.from_tensor_slices(files)
    ds = files_ds.map(get_waveform_and_label, num_parallel_calls=AUTOTUNE)
    ds = ds.map(make_preprocess_fn(commands), num_parallel_calls=AUTOTUNE)
    return ds


def build_model(train_spec_ds, input_shape, num_labels):
    norm_layer = layers.Normalization()
    norm_layer.adapt(data=train_spec_ds.map(lambda spec, label: spec))

    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Resizing(32, 32),
        norm_layer,
        layers.Conv2D(32, 3, activation="relu"),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_labels),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def evaluate(model, test_ds, commands):
    test_spec, test_labels = [], []
    for spec, label in test_ds:
        test_spec.append(spec.numpy())
        test_labels.append(label.numpy())
    test_spec = np.array(test_spec)
    y_true = np.array(test_labels)

    y_pred = np.argmax(model.predict(test_spec), axis=1)
    test_acc = np.mean(y_pred == y_true)
    print(f"Dokładność na zbiorze testowym: {test_acc:.1%}")

    # Macierz pomyłek w konsoli (wiersze = etykieta, kolumny = predykcja)
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(commands)).numpy()
    header = " " * 8 + "".join(f"{c:>7}" for c in commands)
    print("\nMacierz pomyłek (wiersze: etykieta, kolumny: predykcja):")
    print(header)
    for name, row in zip(commands, cm):
        print(f"{name:<8}" + "".join(f"{v:>7}" for v in row))
    return test_acc


def predict_file(model, wav_path, commands):
    audio_binary = tf.io.read_file(str(wav_path))
    audio, rate = tf.audio.decode_wav(contents=audio_binary, desired_channels=1)
    if int(rate) != SAMPLE_RATE:
        print(f"UWAGA: plik ma {int(rate)} Hz, model oczekuje {SAMPLE_RATE} Hz "
              "- wynik może być niepoprawny.")
    waveform = tf.squeeze(audio, axis=-1)
    spectrogram = get_spectrogram(waveform)[tf.newaxis, ...]

    probs = tf.nn.softmax(model(spectrogram)[0]).numpy()

    if len(probs) != len(commands):
        raise ValueError(
            f"Model ma {len(probs)} klas, a lista etykiet {len(commands)}. "
            "Wytrenuj model ponownie.")

    best = int(np.argmax(probs))
    print(f"\nPlik: {wav_path}")
    print(f"Rozpoznane polecenie: '{commands[best]}' ({probs[best]:.1%})")
    for cmd, p in sorted(zip(commands, probs), key=lambda x: -x[1]):
        print(f"  {cmd:<6} {p:.3f}")
    return commands[best]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--predict", default=None,
                        help="ścieżka do pliku WAV - tylko wnioskowanie "
                             "na zapisanym modelu")
    args = parser.parse_args()

    # Tryb predykcji: etykiety wczytywane z pliku zapisanego przy treningu,
    # dzięki czemu kolejność zawsze zgadza się z modelem.
    if args.predict:
        if os.path.exists(LABELS_PATH):
            commands = load_labels()
        else:
            print(f"Brak {LABELS_PATH} - używam posortowanych folderów danych "
                  "(wytrenuj model ponownie, aby zapisać etykiety).")
            commands = get_commands(prepare_dataset())
        print("Polecenia:", commands)
        model = tf.keras.models.load_model(MODEL_PATH)
        predict_file(model, args.predict, commands)
        return

    data_dir = prepare_dataset()
    commands = get_commands(data_dir)
    print("Polecenia:", commands)

    train_files, val_files, test_files = split_files(data_dir)

    train_spec_ds = preprocess_dataset(train_files, commands)
    val_ds = preprocess_dataset(val_files, commands)
    test_ds = preprocess_dataset(test_files, commands)

    for spectrogram, _ in train_spec_ds.take(1):
        input_shape = spectrogram.shape
    print("Kształt wejścia:", input_shape)

    train_ds = (train_spec_ds.batch(args.batch_size)
                .cache().prefetch(AUTOTUNE))
    val_ds = val_ds.batch(args.batch_size).cache().prefetch(AUTOTUNE)

    # Model
    model = build_model(train_spec_ds, input_shape, len(commands))
    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(verbose=1, patience=2)],
    )

    # Ewaluacja
    evaluate(model, test_ds, commands)

    # Zapis modelu i etykiet (w tej samej kolejności co indeksy klas)
    model.save(MODEL_PATH)
    save_labels(commands)
    print(f"\nModel zapisany w: {MODEL_PATH}")
    print(f"Etykiety zapisane w: {LABELS_PATH}")

    # Przykładowe wnioskowanie - plik z folderu "go", więc oczekiwana etykieta to "go"
    # (fragment "nohash" w nazwie pliku NIE oznacza słowa "no")
    sample_file = data_dir / "go" / "004ae714_nohash_0.wav"
    if sample_file.exists():
        print("Oczekiwana etykieta: 'go'")
        predict_file(model, sample_file, commands)


if __name__ == "__main__":
    main()
