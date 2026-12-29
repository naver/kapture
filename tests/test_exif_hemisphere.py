#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

import unittest

import piexif

import kapture
from kapture.converter.exif.export_exif import gps_record_to_exif_dict
from kapture.converter.exif.import_exif import convert_gps_to_kapture_record


class TestExifHemisphere(unittest.TestCase):
    def test_round_trip_keeps_signs(self):
        for lon, lat, alt in [(5.72, 45.18, 212.0), (151.21, -33.87, 3.0), (-43.21, -22.95, -5.0), (0.0, 0.0, 0.0)]:
            with self.subTest(lon=lon, lat=lat, alt=alt):
                exif = gps_record_to_exif_dict(kapture.RecordGnss(lon, lat, alt, 0, 0))
                record = convert_gps_to_kapture_record(piexif.load(piexif.dump(exif)))
                self.assertAlmostEqual(record.x, lon, places=6)
                self.assertAlmostEqual(record.y, lat, places=6)
                self.assertAlmostEqual(record.z, alt, places=6)


if __name__ == '__main__':
    unittest.main()
