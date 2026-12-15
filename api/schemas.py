# -*- coding: utf-8 -*-
"""
api/schemas.py — Pydantic-модели валидации входных данных REST API (Блок 5.1).

Диапазоны и наборы значений соответствуют очищенному слою данных (cleaned):
- винзорированные числовые признаки — границы IQR из Train;
- категориальные — эталонные значения после приведения синонимов.
Некорректный ввод FastAPI отклоняет с ошибкой 422, не доходя до модели.
"""
from typing import Literal

from pydantic import BaseModel, Field


class ChurnFeatures(BaseModel):
    """Признаки одного клиента. Все поля имеют значения по умолчанию,
    чтобы запрос можно было отправить частично (недостающее — средние значения Train)."""

    # --- Числовые (винзорированные границы IQR) ---
    Tenure: float = Field(10.0, ge=0, le=61,
                          description="Стаж клиента, мес.")
    WarehouseToHome: float = Field(13.0, ge=5, le=127,
                                   description="Расстояние до склада, км")
    HourSpendOnApp: float = Field(3.0, ge=0, le=5,
                                  description="Часов в приложении")
    NumberOfAddress: int = Field(3, ge=1, le=22,
                                 description="Число адресов доставки")
    OrderAmountHikeFromlastYear: float = Field(15.0, ge=0, le=26,
                                               description="Прирост суммы заказов за год, %")
    CouponUsed: int = Field(1, ge=0, le=16,
                            description="Использовано купонов")
    OrderCount: int = Field(2, ge=1, le=16,
                            description="Заказов за период (больше 0 — иначе кэшбэк на заказ не определён)")
    DaySinceLastOrder: int = Field(3, ge=0, le=46,
                                   description="Дней с последнего заказа")
    CashbackAmount: float = Field(163.28, ge=0, le=324.99,
                                  description="Средний кэшбэк")

    # --- Категориальные (эталонные значения после очистки) ---
    CityTier: int = Field(1, ge=1, le=3, description="Уровень города")
    PreferredLoginDevice: Literal["Mobile Phone", "Computer", "Phone"] = Field(
        "Mobile Phone", description="Устройство входа (синоним Phone → Mobile Phone применён на слое cleaned)")
    PreferredPaymentMode: Literal["Credit Card", "Debit Card", "E wallet", "UPI", "Cash on Delivery"] = Field(
        "Credit Card", description="Способ оплаты (CC/COD приведены к эталонным значениям)")
    Gender: Literal["Male", "Female"] = Field("Male", description="Пол")
    NumberOfDeviceRegistered: int = Field(4, ge=1, le=6,
                                          description="Зарегистрировано устройств")
    PreferedOrderCat: Literal["Laptop & Accessory", "Mobile Phone", "Fashion", "Others", "Grocery"] = Field(
        "Laptop & Accessory", description="Категория заказов (синоним Mobile → Mobile Phone применён)")
    SatisfactionScore: int = Field(3, ge=1, le=5,
                                   description="Оценка удовлетворённости")
    MaritalStatus: Literal["Single", "Married", "Divorced"] = Field(
        "Single", description="Семейное положение")
    Complain: Literal[0, 1] = Field(0, description="Была ли жалоба (0 — нет, 1 — да)")


class ChurnResponse(BaseModel):
    """Ответ API: вероятности классов и итоговое решение по порогу из model_meta.json."""

    churn: int = Field(..., description="1 — прогноз оттока, 0 — клиент останется")
    churn_probability: float = Field(..., ge=0.0, le=1.0,
                                     description="Вероятность оттока")
    threshold: float = Field(..., description="Порог классификации из model_meta.json")
    inference_time_ms: float = Field(..., description="Время инференса модели, мс (требование < 100)")
    clipped: list = Field(default_factory=list,
                          description="Признаки, значения которых вышли за границы IQR и были ограничены")
