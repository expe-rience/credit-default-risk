"""Request / response contracts for the scoring API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

PayStatus = Annotated[int, Field(ge=-2, le=9, description="-2/-1/0 = on time, 1-9 = months late")]
Amount = Annotated[float, Field(description="NT dollars")]
NonNeg = Annotated[float, Field(ge=0, description="NT dollars")]


class Applicant(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "LIMIT_BAL": 120000,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 2,
                "AGE": 26,
                "PAY_0": -1,
                "PAY_2": 2,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 2,
                "BILL_AMT1": 2682,
                "BILL_AMT2": 1725,
                "BILL_AMT3": 2682,
                "BILL_AMT4": 3272,
                "BILL_AMT5": 3455,
                "BILL_AMT6": 3261,
                "PAY_AMT1": 0,
                "PAY_AMT2": 1000,
                "PAY_AMT3": 1000,
                "PAY_AMT4": 1000,
                "PAY_AMT5": 0,
                "PAY_AMT6": 2000,
            }
        },
    )

    LIMIT_BAL: Annotated[float, Field(gt=0, description="Credit limit, NT dollars")]
    SEX: Annotated[int, Field(ge=1, le=2)]
    EDUCATION: Annotated[int, Field(ge=0, le=6)]
    MARRIAGE: Annotated[int, Field(ge=0, le=3)]
    AGE: Annotated[int, Field(ge=18, le=110)]
    PAY_0: PayStatus
    PAY_2: PayStatus
    PAY_3: PayStatus
    PAY_4: PayStatus
    PAY_5: PayStatus
    PAY_6: PayStatus
    BILL_AMT1: Amount
    BILL_AMT2: Amount
    BILL_AMT3: Amount
    BILL_AMT4: Amount
    BILL_AMT5: Amount
    BILL_AMT6: Amount
    PAY_AMT1: NonNeg
    PAY_AMT2: NonNeg
    PAY_AMT3: NonNeg
    PAY_AMT4: NonNeg
    PAY_AMT5: NonNeg
    PAY_AMT6: NonNeg


class Prediction(BaseModel):
    default_probability: float
    predicted_default: bool
    decision_threshold: float
    model_version: str


class BatchRequest(BaseModel):
    applicants: Annotated[list[Applicant], Field(min_length=1, max_length=1000)]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
