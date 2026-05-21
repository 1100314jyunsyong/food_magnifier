from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from backend.db import get_db

router = APIRouter(tags=['Nutrition'])

@router.get('/nutrition/status')
async def nutrition_status():
    return {'status': 'ok', 'module': 'nutrition'}