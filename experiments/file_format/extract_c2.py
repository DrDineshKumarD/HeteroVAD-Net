"""C2: the 224x224 middle frame goes through JPEG quality 50 (same for both classes) before CLIP."""
import cv2
import extract_features as E

plain = E.middle_frames

def same_jpeg(row, positions):
    for rgb in plain(row, positions):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 50])
        assert ok
        yield cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

E.middle_frames = same_jpeg
if __name__ == "__main__":
    E.main()
