
from pydantic import BaseModel, ConfigDict, Field


class BanknoteInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    variance: float = Field(
        description="Variance of Wavelet Transformed Image"
    )

    skewness: float = Field(
        description="Skewness of Wavelet Transformed Image"
    )

    curtosis: float = Field(
        description="Curtosis of Wavelet Transformed Image"
    )

    entropy: float = Field(
        description="Entropy of Wavelet Transformed Image"
    )
