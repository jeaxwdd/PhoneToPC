"""The phone's pictures as H.264 video: about a seventh of the data of single JPEGs, with the
same objects found in them (measured, see README).

The phone only sends video to a PC that says it understands it (control(), twice a second);
every other PC gets JPEGs as before. A picture that builds on one that was lost is smeared, so
small frames carry spare packets (spares()) and the PC asks for a fresh, complete picture.
"""
import struct
import time

try:
    import av
except ImportError:             # pip install av; until then the phone sends JPEGs
    av = None

START = b"\x00\x00\x00\x01"     # what an H.264 picture begins with (a JPEG: FF D8)
SPARE_EVERY = 8                 # one spare packet per this many (VideoEncoder.kt has the same)
ASK_AGAIN_S = 0.4               # a fresh picture takes a round trip to arrive


def spares(total):
    return (total + SPARE_EVERY - 1) // SPARE_EVERY


def restore(chunks, group, spare):
    """Fill the one missing chunk of a group from its spare packet, the XOR of the others
    ([length u16][data]). Returns the index restored, or None."""
    members = range(group, len(chunks), spares(len(chunks)))
    missing = [i for i in members if chunks[i] is None]
    if len(missing) != 1:
        return None
    value, size = int.from_bytes(spare, "big"), len(spare)
    for i in members:
        if chunks[i] is not None:
            record = len(chunks[i]).to_bytes(2, "big") + chunks[i]
            if len(record) > size:
                return None
            value ^= int.from_bytes(record.ljust(size, b"\0"), "big")
    record = value.to_bytes(size, "big")
    length = int.from_bytes(record[:2], "big")
    if not 0 < length <= size - 2:
        return None
    chunks[missing[0]] = record[2:2 + length]
    return missing[0]


def control(fps, ask):
    """[0 u32][0 u32][0xFFFF][0xFFFF][version u8][pictures per second the PC can use u8][ask u8]
    Built like a person datagram (people.py), so that an older phone ignores it."""
    return struct.pack(">IIHHBBB", 0, 0, 0xFFFF, 0xFFFF, 1, max(5, min(60, int(fps))), ask)


class VideoDecoder:
    """Receiver thread only: every picture has to be decoded, also the ones nobody looks at."""

    def __init__(self):
        self.context = None
        self.last_id = 0
        self.broken = False         # a lost picture is still visible in the new ones
        self.asked = 0.0

    def decode(self, frame_id, data):
        """av.VideoFrame, or None while there is nothing to show."""
        fresh = len(data) > 4 and data[4] & 31 in (5, 7)
        if fresh:
            self.broken = False
        elif self.context is None:
            self.broken = True
            return None
        elif frame_id != self.last_id + 1:
            self.broken = True
        self.last_id = frame_id
        if self.context is None:
            self.context = av.CodecContext.create("h264", "r")      # slice threads: no delay
        try:
            pictures = self.context.decode(av.Packet(data))
        except av.error.FFmpegError:
            pictures = []
        if not pictures:
            self.broken = True
            return None
        return pictures[-1]

    def reset(self):
        self.context = None
        self.broken = False

    def ask(self):
        """True if it is time to ask the phone for a complete picture."""
        now = time.monotonic()
        if not self.broken or now - self.asked < ASK_AGAIN_S:
            return False
        self.asked = now
        return True


def to_rgb(picture):
    """The phone's pictures are full range BT.601, like its JPEGs."""
    return picture.to_ndarray(format="rgb24", src_colorspace="ITU601", src_color_range="JPEG")
