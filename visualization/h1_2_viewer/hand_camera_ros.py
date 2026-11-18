"""Read-only wrist images; independent latest-frame mailboxes, no 3D extrinsics."""
from .head_camera_ros import decode_rgb, decode_depth


def attach(node, profile):
    from sensor_msgs.msg import Image
    for side in ('left', 'right'):
        for kind in ('rgb', 'depth'):
            topic = profile.settings['hand_cameras'][side][kind + '_topic']
            if topic:
                node.subscribe(topic, Image, f'camera_{side}_{kind}')


def drain(pending, dashboard, profile):
    settings = profile.settings['hand_cameras']
    for side in ('left', 'right'):
        for kind in ('rgb', 'depth'):
            stream = f'camera_{side}_{kind}'
            msg = pending.get(stream)
            if msg is None:
                continue
            dashboard.accept(stream)
            # Drop superseded samples before decoding or JPEG encoding.
            if not dashboard.due(stream, settings[kind + '_hz']):
                continue
            try:
                pixels = decode_depth(msg) if kind == 'depth' else decode_rgb(msg)
                dashboard.hand_image(side, kind, pixels)
                dashboard.errors.pop(stream, None)
            except (ValueError, TypeError, BufferError) as exc:
                dashboard.errors[stream] = str(exc)
