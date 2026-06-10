from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime
import os

Base = declarative_base()


class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    scans = relationship("Scan", back_populates="user")


class Product(Base):
    __tablename__ = 'products'

    id = Column(Integer, primary_key=True, autoincrement=True)
    barcode = Column(String(50), unique=True, nullable=True)
    name = Column(String(255), nullable=False)
    brand = Column(String(255), nullable=True)
    category = Column(String(100), nullable=True)
    serving_size = Column(String(100), nullable=True)
    calories = Column(Float, nullable=True)
    protein = Column(Float, nullable=True)
    total_fat = Column(Float, nullable=True)
    saturated_fat = Column(Float, nullable=True)
    trans_fat = Column(Float, nullable=True)
    sodium = Column(Float, nullable=True)
    cholesterol = Column(Float, nullable=True)
    carbohydrates = Column(Float, nullable=True)
    fiber = Column(Float, nullable=True)
    sugar = Column(Float, nullable=True)
    vitamin_d = Column(Float, nullable=True)
    calcium = Column(Float, nullable=True)
    iron = Column(Float, nullable=True)
    potassium = Column(Float, nullable=True)
    ingredients = Column(Text, nullable=True)
    health_score = Column(Float, nullable=True)
    classification = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    scans = relationship("Scan", back_populates="product")


class Scan(Base):
    __tablename__ = 'scans'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    product_id = Column(Integer, ForeignKey('products.id'), nullable=True)
    image_path = Column(String(500), nullable=False)
    extracted_text = Column(Text, nullable=True)
    health_score = Column(Float, nullable=True)
    classification = Column(String(50), nullable=True)
    explanation = Column(Text, nullable=True)
    recommendations = Column(Text, nullable=True)
    llm_insight = Column(Text, nullable=True)
    scan_timestamp = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="scans")
    product = relationship("Product", back_populates="scans")


class Recommendation(Base):
    __tablename__ = 'recommendations'

    id = Column(Integer, primary_key=True, autoincrement=True)
    scan_id = Column(Integer, ForeignKey('scans.id'), nullable=False)
    recommendation_type = Column(String(50), nullable=False)
    recommendation_text = Column(Text, nullable=False)
    priority = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)

    scan = relationship("Scan")


class DatabaseManager:
    def __init__(self, db_path: str = "database/eatsafe.db"):
        self.db_path = db_path
        self.engine = None
        self.Session = None
        self._init_database()

    def _init_database(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.engine = create_engine(f'sqlite:///{self.db_path}', echo=False)
        Base.metadata.create_all(self.engine)
        Session = sessionmaker(bind=self.engine)
        self.Session = Session

    def get_session(self):
        return self.Session()

    def add_user(self, username: str, email: str, password_hash: str) -> User:
        session = self.get_session()
        user = User(username=username, email=email, password_hash=password_hash)
        session.add(user)
        session.commit()
        session.refresh(user)
        session.close()
        return user

    def get_user(self, user_id: int = None, username: str = None, email: str = None) -> User:
        session = self.get_session()
        query = session.query(User)
        if user_id:
            user = query.filter(User.id == user_id).first()
        elif username:
            user = query.filter(User.username == username).first()
        elif email:
            user = query.filter(User.email == email).first()
        else:
            user = None
        session.close()
        return user

    def add_product(self, product_data: dict) -> Product:
        session = self.get_session()
        product = Product(**product_data)
        session.add(product)
        session.commit()
        session.refresh(product)
        session.close()
        return product

    def get_product(self, product_id: int = None, barcode: str = None) -> Product:
        session = self.get_session()
        query = session.query(Product)
        if product_id:
            product = query.filter(Product.id == product_id).first()
        elif barcode:
            product = query.filter(Product.barcode == barcode).first()
        else:
            product = None
        session.close()
        return product

    def add_scan(self, scan_data: dict) -> Scan:
        session = self.get_session()
        scan = Scan(**scan_data)
        session.add(scan)
        session.commit()
        session.refresh(scan)
        session.close()
        return scan

    def get_user_scans(self, user_id: int, limit: int = 50) -> list:
        session = self.get_session()
        scans = session.query(Scan).filter(
            Scan.user_id == user_id
        ).order_by(Scan.scan_timestamp.desc()).limit(limit).all()
        session.close()
        return scans

    def get_scan(self, scan_id: int) -> Scan:
        session = self.get_session()
        scan = session.query(Scan).filter(Scan.id == scan_id).first()
        session.close()
        return scan

    def add_recommendation(self, scan_id: int, rec_type: str, text: str, priority: int = 1) -> Recommendation:
        session = self.get_session()
        recommendation = Recommendation(
            scan_id=scan_id,
            recommendation_type=rec_type,
            recommendation_text=text,
            priority=priority
        )
        session.add(recommendation)
        session.commit()
        session.refresh(recommendation)
        session.close()
        return recommendation
