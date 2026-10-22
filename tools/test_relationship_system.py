"""
Automated Test Suite for Child ID & Relationship Management System
==================================================================
Runs unit tests within the Flask application context.
"""

import os
import sys
import unittest
import json

# Add backend directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app import app, db
from auth import User, ChildProfile, ParentChildMap, TeacherChildMap, generate_child_id

class TestRelationshipSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not getattr(app, "_test_db_initialized", False):
            from sqlalchemy.pool import StaticPool
            app.config["TESTING"] = True
            app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
            app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
            app.extensions.pop("sqlalchemy", None)
            db.init_app(app)
            app._test_db_initialized = True

    def setUp(self):
        self.app_context = app.app_context()
        self.app_context.push()
        db.drop_all()
        db.create_all()
        from auth import run_migrations
        run_migrations(db)
        self.client = app.test_client()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_database_schema(self):
        """Test if all required tables and columns are created."""
        from sqlalchemy import inspect
        inspector = inspect(db.engine)
        tables = inspector.get_table_names()
        
        self.assertIn("users", tables)
        self.assertIn("child_profiles", tables)
        self.assertIn("parent_child_map", tables)
        self.assertIn("teacher_child_map", tables)
        
        # Check role column in users
        columns = [c["name"] for c in inspector.get_columns("users")]
        self.assertIn("role", columns)

    def test_child_id_generation(self):
        """Test that Child ID is generated sequentially (ASD001, ASD002, etc.)"""
        # Initially, no profiles exist
        id_1 = generate_child_id()
        self.assertEqual(id_1, "ASD001")
        
        # Create a user and a profile
        u1 = User(username="child1", password="hashed_password", role="child")
        db.session.add(u1)
        db.session.flush()
        
        p1 = ChildProfile(
            child_id=id_1,
            user_id=u1.id,
            child_name="Child One",
            age=8,
            sensory_sensitivity="Low",
            preferred_modality="Visual"
        )
        db.session.add(p1)
        db.session.commit()
        
        # Next should be ASD002
        id_2 = generate_child_id()
        self.assertEqual(id_2, "ASD002")

    def test_registration_flow(self):
        """Test API registration for Child, Parent, and Teacher."""
        # 1. Register a Parent
        resp = self.client.post("/register", json={
            "username": "test_parent",
            "password": "password123",
            "role": "parent"
        })
        self.assertEqual(resp.status_code, 201)
        data = json.loads(resp.data)
        self.assertTrue(data["success"])
        self.assertNotIn("child_id", data)
        
        # Verify parent user was created
        parent_user = User.query.filter_by(username="test_parent").first()
        self.assertIsNotNone(parent_user)
        self.assertEqual(parent_user.role, "parent")

        # 2. Register a Child (requires extra fields)
        resp = self.client.post("/register", json={
            "username": "test_child",
            "password": "password123",
            "role": "child",
            "child_name": "Test Kid",
            "age": 7,
            "sensory_sensitivity": "Medium",
            "preferred_modality": "Visual"
        })
        self.assertEqual(resp.status_code, 201)
        data = json.loads(resp.data)
        self.assertTrue(data["success"])
        self.assertEqual(data["child_id"], "ASD001")
        
        # Verify child user & profile were created
        child_user = User.query.filter_by(username="test_child").first()
        self.assertIsNotNone(child_user)
        self.assertEqual(child_user.role, "child")
        
        profile = ChildProfile.query.filter_by(child_id="ASD001").first()
        self.assertIsNotNone(profile)
        self.assertEqual(profile.child_name, "Test Kid")
        self.assertEqual(profile.age, 7)

    def test_linking_and_assignment_apis(self):
        """Test linking children to parents and assigning to teachers via APIs."""
        # Register a Parent
        self.client.post("/register", json={"username": "parent1", "password": "password123", "role": "parent"})
        # Register a Teacher
        self.client.post("/register", json={"username": "teacher1", "password": "password123", "role": "teacher"})
        # Register a Child (leads to child_id = ASD001)
        self.client.post("/register", json={
            "username": "child1", "password": "password123", "role": "child",
            "child_name": "Autistic Child", "age": 6, "sensory_sensitivity": "High", "preferred_modality": "Calm"
        })

        # --- Parent Linking Test ---
        # Login parent
        login_resp = self.client.post("/login", json={"username": "parent1", "password": "password123"})
        self.assertEqual(login_resp.status_code, 200)
        
        # Link child ASD001
        link_resp = self.client.post("/api/parent/link-child", json={"child_id": "ASD001"})
        self.assertEqual(link_resp.status_code, 200)
        link_data = json.loads(link_resp.data)
        self.assertEqual(link_data["message"], "Child linked successfully")
        self.assertEqual(link_data["child_name"], "Autistic Child")
        
        # Query parent's children
        list_resp = self.client.get("/api/parent/children")
        self.assertEqual(list_resp.status_code, 200)
        children = json.loads(list_resp.data)
        self.assertEqual(len(children), 1)
        self.assertEqual(children[0]["child_id"], "ASD001")
        self.assertEqual(children[0]["child_name"], "Autistic Child")

        # Log out
        self.client.get("/logout")

        # --- Teacher Assignment Test ---
        # Login teacher
        login_resp = self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        self.assertEqual(login_resp.status_code, 200)
        
        # Assign child ASD001
        assign_resp = self.client.post("/api/teacher/assign-child", json={"child_id": "ASD001"})
        self.assertEqual(assign_resp.status_code, 200)
        assign_data = json.loads(assign_resp.data)
        self.assertEqual(assign_data["message"], "Child assigned successfully")
        self.assertEqual(assign_data["child_name"], "Autistic Child")
        
        # Query teacher's children
        list_resp = self.client.get("/api/teacher/children")
        self.assertEqual(list_resp.status_code, 200)
        children = json.loads(list_resp.data)
        self.assertEqual(len(children), 1)
        self.assertEqual(children[0]["child_id"], "ASD001")
        self.assertEqual(children[0]["child_name"], "Autistic Child")

        # Query profile endpoint
        prof_resp = self.client.get("/api/child/profile/ASD001")
        self.assertEqual(prof_resp.status_code, 200)
        prof_data = json.loads(prof_resp.data)
        self.assertEqual(prof_data["child_name"], "Autistic Child")
        self.assertEqual(prof_data["age"], 6)

if __name__ == "__main__":
    unittest.main()
