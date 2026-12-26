#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:12:04 2026

@author: alexo28
"""
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def plot_mel_spectrogram(
    audio_path: str,
    save_path: str | None = None,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> np.ndarray:
    """
    Вычисляет и отрисовывает мел-спектрограмму для аудиофайла.

    :param audio_path: Путь к входному аудиофайлу (wav, mp3, m4a и др.)
    :param save_path: Путь для сохранения картинки (если None — выведет на экран)
    :param sr: Частота дискретизации (Гц)
    :param n_fft: Размер окна БПФ (FFT)
    :param hop_length: Шаг смещения окна (в сэмплах)
    :param n_mels: Количество мел-фильтров
    :return: Двумерный массив мел-спектрограммы в децибелах (дБ)
    """
    # 1. Загружаем аудио (приводится к моно и нужной частоте дискретизации)
    y, sr = librosa.load(audio_path, sr=sr)

    # 2. Вычисляем мел-спектрограмму (в единицах мощности)
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    # 3. Переводим амплитуду/мощность в логарифмическую шкалу (децибелы)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 4. Отрисовка
    plt.figure(figsize=(12, 5))
    img = librosa.display.specshow(
        mel_spec_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop_length,
        cmap="magma",
    )
    plt.colorbar(img, format="%+2.0f dB")
    plt.title(f"Мел-спектрограмма: {audio_path.split('/')[-1]}")
    plt.xlabel("Время (с)")
    plt.ylabel("Частота (Гц)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()

    return mel_spec_db
