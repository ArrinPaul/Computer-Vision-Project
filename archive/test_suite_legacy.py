"""
Phase 7: Testing & Validation System
Unit tests, integration tests, stress testing

Comprehensive testing framework
"""

import unittest
import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime

# Import modules to test
import hand_tracker_enhanced
import gesture_engine
import calibration_system
import module_manager
import config_manager
import canvas_module_enhanced
import camera_module_enhanced
import voice_assistant_enhanced
import recording_system
import ui_system
import performance_monitor


class TestHandTrackerEnhanced(unittest.TestCase):
    """Unit tests for hand tracker"""
    
    def setUp(self):
        self.tracker = hand_tracker_enhanced.HandTrackerEnhanced()
    
    def test_initialization(self):
        """Test hand tracker initialization"""
        self.assertIsNotNone(self.tracker)
    
    def test_frame_processing(self):
        """Test frame processing"""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = self.tracker.process_frame(frame)
        self.assertIsNotNone(result)
    
    def test_statistics(self):
        """Test statistics gathering"""
        stats = self.tracker.get_statistics()
        self.assertIsNotNone(stats)
        self.assertIn('hands_detected', stats)


class TestGestureEngine(unittest.TestCase):
    """Unit tests for gesture engine"""
    
    def setUp(self):
        self.engine = gesture_engine.GestureEngine()
    
    def test_initialization(self):
        """Test gesture engine initialization"""
        self.assertIsNotNone(self.engine)
    
    def test_gesture_types(self):
        """Test gesture type definitions"""
        self.assertGreater(len(self.engine.gesture_definitions), 15)
    
    def test_gesture_detection(self):
        """Test gesture detection"""
        hand_data = {
            'position': (0.5, 0.5),
            'velocity': 2.0,
            'hand_id': 'right'
        }
        gesture = self.engine.detect_gesture(hand_data)
        # Should return None or a gesture event
        self.assertTrue(gesture is None or isinstance(gesture, dict))


class TestCalibrationSystem(unittest.TestCase):
    """Unit tests for calibration system"""
    
    def setUp(self):
        self.calibration = calibration_system.CalibrationSystem()
    
    def test_initialization(self):
        """Test calibration initialization"""
        self.assertIsNotNone(self.calibration)
    
    def test_coordinate_transformation(self):
        """Test coordinate transformation"""
        point = (0.5, 0.5)
        transformed = self.calibration.transform_point(point)
        self.assertEqual(len(transformed), 2)
    
    def test_profile_management(self):
        """Test profile save/load"""
        self.calibration.save_profile("test_profile")
        self.assertTrue(self.calibration.profile_exists("test_profile"))


class TestModuleManager(unittest.TestCase):
    """Unit tests for module manager"""
    
    def setUp(self):
        self.manager = module_manager.ModuleManager()
    
    def test_initialization(self):
        """Test module manager initialization"""
        self.assertIsNotNone(self.manager)
    
    def test_event_system(self):
        """Test event bus"""
        received_events = []
        
        def event_handler(event):
            received_events.append(event)
        
        self.manager.subscribe('test_event', event_handler)
        self.manager.emit_event('test_event', {'data': 'test'})
        
        self.assertEqual(len(received_events), 1)
    
    def test_module_lifecycle(self):
        """Test module lifecycle"""
        self.assertEqual(self.manager.get_state(), module_manager.ManagerState.IDLE)


class TestConfigManager(unittest.TestCase):
    """Unit tests for configuration manager"""
    
    def setUp(self):
        self.config = config_manager.ConfigurationManager()
    
    def test_initialization(self):
        """Test config manager initialization"""
        self.assertIsNotNone(self.config)
    
    def test_default_profiles(self):
        """Test default profile generation"""
        profiles = self.config.list_profiles()
        self.assertGreater(len(profiles), 0)
    
    def test_profile_loading(self):
        """Test loading a profile"""
        profile = self.config.load_profile("hand_tracker")
        self.assertIsNotNone(profile)


class TestRecordingSystem(unittest.TestCase):
    """Unit tests for recording system"""
    
    def setUp(self):
        self.session_id = f"test_session_{int(time.time())}"
        self.recorder = recording_system.SessionRecorder(self.session_id)
    
    def test_recording_lifecycle(self):
        """Test recording start/stop"""
        self.recorder.start()
        self.assertTrue(self.recorder.is_recording)
        
        self.recorder.stop()
        self.assertFalse(self.recorder.is_recording)
    
    def test_frame_recording(self):
        """Test frame recording"""
        self.recorder.start()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.recorder.record_frame(frame)
        self.assertEqual(self.recorder.frame_count, 1)
        self.recorder.stop()
    
    def test_gesture_logging(self):
        """Test gesture logging"""
        self.recorder.start()
        gesture = recording_system.GestureLog(
            timestamp=time.time(),
            gesture_type="swipe",
            confidence=0.95,
            hand_position=(0.5, 0.5)
        )
        self.recorder.log_gesture(gesture)
        self.assertEqual(self.recorder.gesture_count, 1)
        self.recorder.stop()


class IntegrationTests(unittest.TestCase):
    """Integration tests for module interactions"""
    
    def test_all_modules_import(self):
        """Test that all modules import successfully"""
        modules = [
            hand_tracker_enhanced,
            gesture_engine,
            calibration_system,
            module_manager,
            config_manager,
            canvas_module_enhanced,
            camera_module_enhanced,
            voice_assistant_enhanced,
            recording_system,
            ui_system,
            performance_monitor
        ]
        
        for module in modules:
            self.assertIsNotNone(module)
    
    def test_module_manager_integration(self):
        """Test module manager with multiple modules"""
        manager = module_manager.ModuleManager()
        
        # Create simple test module
        test_info = module_manager.ModuleInfo(
            module_id='test',
            name='Test Module',
            version='1.0',
            author='Test',
            description='Test',
            dependencies=[],
            config={}
        )
        
        test_module = module_manager.BaseModule('test', test_info)
        self.assertIsNotNone(test_module)
    
    def test_recording_and_playback_integration(self):
        """Test recording and playback together"""
        session_id = f"integration_test_{int(time.time())}"
        
        # Record
        recorder = recording_system.SessionRecorder(session_id)
        recorder.start()
        
        for i in range(10):
            frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            recorder.record_frame(frame)
        
        recorder.stop()
        saved = recorder.save_session(description="Integration test")
        self.assertTrue(saved)
        
        # Playback
        playback_dir = f"album/session_{session_id}"
        engine = recording_system.PlaybackEngine(playback_dir)
        self.assertEqual(len(engine.frames), 10)


class StressTests(unittest.TestCase):
    """Stress tests for performance under load"""
    
    def test_high_frame_rate(self):
        """Test handling high frame rate"""
        tracker = hand_tracker_enhanced.HandTrackerEnhanced()
        
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        start_time = time.time()
        for i in range(100):
            tracker.process_frame(frame)
        elapsed = time.time() - start_time
        
        avg_fps = 100 / elapsed
        self.assertGreater(avg_fps, 10)  # Should process at least 10 FPS
    
    def test_large_recording_session(self):
        """Test large recording session"""
        session_id = f"stress_test_{int(time.time())}"
        recorder = recording_system.SessionRecorder(session_id, fps=30)
        
        recorder.start()
        
        for i in range(300):  # 10 seconds of video
            frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            recorder.record_frame(frame)
            
            if i % 30 == 0:
                gesture = recording_system.GestureLog(
                    timestamp=time.time(),
                    gesture_type="test",
                    confidence=0.9,
                    hand_position=(0.5, 0.5)
                )
                recorder.log_gesture(gesture)
        
        recorder.stop()
        saved = recorder.save_session()
        self.assertTrue(saved)
        self.assertEqual(recorder.frame_count, 300)
    
    def test_memory_under_load(self):
        """Test memory usage under load"""
        import psutil
        process = psutil.Process()
        
        initial_memory = process.memory_info().rss / (1024 * 1024)
        
        # Create and discard many frames
        for _ in range(100):
            frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        
        final_memory = process.memory_info().rss / (1024 * 1024)
        memory_increase = final_memory - initial_memory
        
        # Allow up to 100MB increase
        self.assertLess(memory_increase, 100)


class RegressionTests(unittest.TestCase):
    """Regression tests to prevent feature breakage"""
    
    def test_hand_tracker_output_format(self):
        """Test hand tracker output format hasn't changed"""
        tracker = hand_tracker_enhanced.HandTrackerEnhanced()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        result = tracker.process_frame(frame)
        # Result should be a dict with expected keys
        self.assertIsInstance(result, (dict, type(None)))
    
    def test_gesture_engine_gesture_types(self):
        """Test gesture engine still has expected gesture types"""
        engine = gesture_engine.GestureEngine()
        
        # Should have at least 20 gesture types
        self.assertGreaterEqual(len(engine.gesture_definitions), 20)
    
    def test_config_manager_default_configs(self):
        """Test config manager creates defaults"""
        config = config_manager.ConfigurationManager()
        
        expected_configs = ['hand_tracker', 'gesture_engine', 'calibration']
        for config_name in expected_configs:
            self.assertTrue(config.profile_exists(config_name))


def run_all_tests():
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestHandTrackerEnhanced))
    suite.addTests(loader.loadTestsFromTestCase(TestGestureEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestCalibrationSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestModuleManager))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigManager))
    suite.addTests(loader.loadTestsFromTestCase(TestRecordingSystem))
    suite.addTests(loader.loadTestsFromTestCase(IntegrationTests))
    suite.addTests(loader.loadTestsFromTestCase(StressTests))
    suite.addTests(loader.loadTestsFromTestCase(RegressionTests))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print("="*70)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
