from decimal import Decimal
from typing import Optional, Union
from pydantic import BaseModel, Field

MoneyInput = Union[Decimal, int, float, str]

class LoginRequest(BaseModel):
    username: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    password: str
    name: str
    voice_passphrase: str
    mpin: str
    initial_savings: MoneyInput = 1000
    initial_checking: MoneyInput = 500
    voice_audio_base64: Optional[str] = None
    voice_audio_mime: Optional[str] = None
    security_question: Optional[str] = None
    security_answer: Optional[str] = None
    face_image_base64: Optional[str] = None
    language: Optional[str] = "en-in"

class FaceLoginRequest(BaseModel):
    username: str
    frames: list[str] = Field(..., min_length=1, max_length=5)



class VoiceLoginRequest(BaseModel):
    username: Optional[str] = None
    passphrase: str
    voice_audio_base64: Optional[str] = None
    voice_audio_mime: Optional[str] = None

class ChatRequest(BaseModel):
    message: str
    username: str
    language: Optional[str] = "en-IN"

class ResetPasswordRequest(BaseModel):
    username: str
    security_answer: str
    new_password: str
    language: Optional[str] = "en-in"

class DirectPaymentRequest(BaseModel):
    username: str
    recipient_username: str
    amount: MoneyInput
    source_account: str
    mpin: Optional[str] = None
    frames: Optional[list[str]] = Field(default=None, min_length=1, max_length=5)


class FacePaymentApproveRequest(BaseModel):
    pending_id: str
    frames: list[str] = Field(..., min_length=1, max_length=5)
    mpin: Optional[str] = None
    confirmed: bool = False


class CancelPendingTransferRequest(BaseModel):
    pending_id: str

class ResetVoiceRequest(BaseModel):
    username: str
    security_answer: str
    mpin: str
    new_voice_phrase: str
    voice_audio_base64: Optional[str] = None
    voice_audio_mime: Optional[str] = None

class ResetFaceRequest(BaseModel):
    username: str
    security_answer: str
    mpin: str
    face_image_base64: str

