import pygame
import random
import sys
import os
import cv2
import numpy as np
import imageio

pygame.init()
pygame.mixer.init()


SCREEN_WIDTH = 500
SCREEN_HEIGHT = 700
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Catch Sharmaine - The Orange")

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)
GRAY = (128, 128, 128)

MIRROR_CAMERA = True
INVERT_CONTROL = False
SMOOTHING = 0.3
POINT_MAX_SIZE = 20


catch_sound = None
if os.path.exists("sound1.wav"):
    try:
        catch_sound = pygame.mixer.Sound("sound1.wav")
    except pygame.error:
        print("Could not load sound1.wav")

bgm_loaded = False
if os.path.exists("bgm.mp3"):
    try:
        pygame.mixer.music.load("bgm.mp3")
        bgm_loaded = True
    except pygame.error:
        print("Could not load bgm.mp3")
else:
    print("bgm.mp3 not found, no background music")

game_over_sound = None
if os.path.exists("gameover.mp3"):
    try:
        game_over_sound = pygame.mixer.Sound("gameover.mp3")
    except pygame.error:
        print("Could not load gameover.mp3")

game_over_img = None
if os.path.exists("gameover.jpg"):
    try:
        img = pygame.image.load("gameover.jpg").convert()
        game_over_img = pygame.transform.scale(img, (SCREEN_WIDTH, SCREEN_HEIGHT))
    except pygame.error:
        print("Could not load gameover.jpg")

gameover_text_img = None
if os.path.exists("gameovertext.png"):
    try:
        img = pygame.image.load("gameovertext.png").convert_alpha()
        max_width = SCREEN_WIDTH - 60   # 440
        max_height = 200
        scale = min(max_width / img.get_width(), max_height / img.get_height(), 1.0)
        if scale < 1.0:
            new_w = int(img.get_width() * scale)
            new_h = int(img.get_height() * scale)
            gameover_text_img = pygame.transform.smoothscale(img, (new_w, new_h))
        else:
            gameover_text_img = img
    except pygame.error:
        print("Could not load gameovertext.png")
else:
    print("gameovertext.png not found")

# Game variables
initial_fruit_speed = 5
lives = 3
score = 0
font_small = pygame.font.SysFont(None, 24)
font_large = pygame.font.SysFont(None, 48)
font_button = pygame.font.SysFont(None, 36)
font_score = pygame.font.SysFont(None, 72)

clock = pygame.time.Clock()
FPS = 60
smoothed_norm_x = 0.5

PREVIEW_W = 120
PREVIEW_H = 90

background_img = None
if os.path.exists("bg.png"):
    try:
        bg = pygame.image.load("bg.png").convert()
        background_img = pygame.transform.scale(bg, (SCREEN_WIDTH, SCREEN_HEIGHT))
    except pygame.error:
        print("Could not load bg.png")

start_bg_frames = []
start_bg_frame_delay = 0.1
if os.path.exists("image.gif"):
    try:
        reader = imageio.get_reader("image.gif")
        for frame in reader:
            surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            surface = pygame.transform.scale(surface, (SCREEN_WIDTH, SCREEN_HEIGHT))
            start_bg_frames.append(surface.convert())
        reader.close()
        try:
            meta = imageio.get_reader("image.gif").get_meta_data()
            if 'duration' in meta:
                start_bg_frame_delay = meta['duration'] / 1000.0
            elif 'fps' in meta:
                start_bg_frame_delay = 1.0 / meta['fps']
        except:
            pass
    except Exception as e:
        print(f"Could not load image.gif: {e}")
        start_bg_frames = []

# Tracking
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = None

def load_point_image():
    if os.path.exists("point.png"):
        try:
            img = pygame.image.load("point.png").convert_alpha()
            orig_w, orig_h = img.get_width(), img.get_height()
            scale = min(POINT_MAX_SIZE / orig_w, POINT_MAX_SIZE / orig_h, 1.0)
            if scale < 1.0:
                new_w = int(orig_w * scale)
                new_h = int(orig_h * scale)
                img = pygame.transform.smoothscale(img, (new_w, new_h))
            return img
        except pygame.error:
            print("Could not load point.png, using fallback dot")
    return None

point_img = load_point_image()
if point_img:
    point_w, point_h = point_img.get_width(), point_img.get_height()
else:
    point_w = point_h = 8

def get_face_and_nose():
    global smoothed_norm_x
    ret, frame = cap.read()
    if not ret:
        return None, None, None, None
    if MIRROR_CAMERA:
        frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
    if len(faces) > 0:
        x, y, w, h = faces[0]
        nose_x = x + w // 2
        nose_y = y + h // 2
        frame_w = frame.shape[1]
        raw_norm = nose_x / frame_w
        if INVERT_CONTROL:
            control_norm = 1.0 - raw_norm
        else:
            control_norm = raw_norm
        smoothed_norm_x = SMOOTHING * control_norm + (1 - SMOOTHING) * smoothed_norm_x
        return smoothed_norm_x, nose_x, nose_y, frame
    return None, None, None, frame

def load_image(file_path, max_width, max_height, fallback_color=None, fallback_size=(50, 50)):
    if os.path.exists(file_path):
        try:
            img = pygame.image.load(file_path).convert_alpha()
            orig_width, orig_height = img.get_width(), img.get_height()
            scale = min(max_width / orig_width, max_height / orig_height, 1.0)
            if scale < 1.0:
                new_width = int(orig_width * scale)
                new_height = int(orig_height * scale)
                img = pygame.transform.smoothscale(img, (new_width, new_height))
            return img
        except pygame.error:
            print(f"Could not load {file_path}, using fallback")
    if fallback_color:
        surf = pygame.Surface(fallback_size, pygame.SRCALPHA)
        surf.fill(fallback_color)
        return surf
    return None

def draw_rounded_rect_alpha(surface, color_rgba, rect, radius=10):
    s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    r = min(radius, rect.width // 2, rect.height // 2)
    pygame.draw.rect(s, color_rgba, pygame.Rect(r, 0, rect.width - 2 * r, rect.height))
    pygame.draw.rect(s, color_rgba, pygame.Rect(0, r, rect.width, rect.height - 2 * r))
    pygame.draw.circle(s, color_rgba, (r, r), r)
    pygame.draw.circle(s, color_rgba, (rect.width - r, r), r)
    pygame.draw.circle(s, color_rgba, (r, rect.height - r), r)
    pygame.draw.circle(s, color_rgba, (rect.width - r, rect.height - r), r)
    surface.blit(s, (rect.x, rect.y))

def display_text(text, font, color, x, y, center=True, right_align=False, margin=8, bg_box=False):
    rendered = font.render(text, True, color)
    text_rect = rendered.get_rect()
    if center:
        text_rect.center = (x, y)
    elif right_align:
        text_rect.right = SCREEN_WIDTH - margin
        text_rect.top = y
    else:
        text_rect.topleft = (x, y)
    if text_rect.left < 0:
        text_rect.left = margin
    if text_rect.right > SCREEN_WIDTH:
        text_rect.right = SCREEN_WIDTH - margin

    if bg_box:
        pad_x, pad_y = 10, 5
        box_rect = pygame.Rect(
            text_rect.left - pad_x,
            text_rect.top - pad_y,
            text_rect.width + pad_x * 2,
            text_rect.height + pad_y * 2
        )
        draw_rounded_rect_alpha(screen, (0, 0, 0, 150), box_rect, radius=10)

    screen.blit(rendered, text_rect)

class Button:
    def __init__(self, x, y, width, height, image_path, action):
        self.rect = pygame.Rect(x, y, width, height)
        self.action = action
        self.image = None
        self.image_rect = None
        if os.path.exists(image_path):
            try:
                img = pygame.image.load(image_path).convert_alpha()
                img_w, img_h = img.get_size()
                scale = min(width / img_w, height / img_h)
                new_w = int(img_w * scale)
                new_h = int(img_h * scale)
                self.image = pygame.transform.smoothscale(img, (new_w, new_h))
                self.image_rect = self.image.get_rect(center=self.rect.center)
            except pygame.error:
                print(f"Could not load {image_path}, using fallback")
        if self.image is None:
            self.surf = pygame.Surface((width, height))
            self.surf.fill(GRAY)
            pygame.draw.rect(self.surf, BLACK, self.surf.get_rect(), 2)
            text = "START" if "start" in image_path.lower() else "EXIT"
            text_surf = font_button.render(text, True, BLACK)
            text_rect = text_surf.get_rect(center=(width // 2, height // 2))
            self.surf.blit(text_surf, text_rect)

    def draw(self, surface):
        if self.image:
            surface.blit(self.image, self.image_rect)
        else:
            surface.blit(self.surf, self.rect)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.action()

class Basket:
    def __init__(self):
        self.image = load_image("basket.png", max_width=100, max_height=70,
                                fallback_color=BLUE, fallback_size=(80, 40))
        if self.image:
            self.width = self.image.get_width()
            self.height = self.image.get_height()
        else:
            self.width = 80
            self.height = 40
        self.x = SCREEN_WIDTH // 2 - self.width // 2
        self.y = SCREEN_HEIGHT - self.height - 20

    def move_to(self, norm_x):
        target_x = norm_x * SCREEN_WIDTH - self.width // 2
        self.x = max(0, min(target_x, SCREEN_WIDTH - self.width))

    def draw(self):
        if self.image:
            screen.blit(self.image, (self.x, self.y))
        else:
            pygame.draw.rect(screen, BLACK, (self.x, self.y, self.width, self.height))
            pygame.draw.rect(screen, BLUE, (self.x, self.y - 4, self.width, 4))

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.width, self.height)

class Orange:
    def __init__(self, speed):
        self.image = load_image("orange.png", max_width=40, max_height=40,
                                fallback_color=RED, fallback_size=(25, 25))
        if self.image:
            self.width = self.image.get_width()
            self.height = self.image.get_height()
        else:
            self.width = self.height = 25
        self.x = random.randint(0, SCREEN_WIDTH - self.width)
        self.y = -self.height
        self.speed = speed

    def fall(self):
        self.y += self.speed

    def draw(self):
        if self.image:
            screen.blit(self.image, (self.x, self.y))
        else:
            center_x = self.x + self.width // 2
            center_y = self.y + self.height // 2
            radius = min(self.width, self.height) // 2
            pygame.draw.circle(screen, RED, (center_x, center_y), radius)
            eye_radius = max(2, radius // 4)
            pygame.draw.circle(screen, WHITE, (self.x + self.width // 3, self.y + self.height // 3), eye_radius)
            pygame.draw.circle(screen, WHITE, (self.x + 2 * self.width // 3, self.y + self.height // 3), eye_radius)

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.width, self.height)

    def off_screen(self):
        return self.y > SCREEN_HEIGHT

def start_game():
    global running_menu
    running_menu = False
    game_loop()

def quit_game():
    pygame.quit()
    sys.exit()

def show_menu():
    global running_menu, start_bg_frames
    if bgm_loaded and not pygame.mixer.music.get_busy():
        pygame.mixer.music.play(-1)

    running_menu = True
    button_width = 200
    button_height = 50
    start_button = Button(
        SCREEN_WIDTH // 2 - button_width // 2,
        SCREEN_HEIGHT // 2 - 30,
        button_width, button_height,
        "start.png",
        start_game
    )
    quit_button = Button(
        SCREEN_WIDTH // 2 - button_width // 2,
        SCREEN_HEIGHT // 2 + 40,
        button_width, button_height,
        "exit.png",
        quit_game
    )
    buttons = [start_button, quit_button]

    if start_bg_frames:
        frame_index = 0
        last_frame_time = pygame.time.get_ticks()
        frame_delay_ms = int(start_bg_frame_delay * 1000)
    else:
        frame_index = None

    menu_clock = pygame.time.Clock()
    MENU_FPS = 30

    while running_menu:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            for button in buttons:
                button.handle_event(event)

        if start_bg_frames:
            now = pygame.time.get_ticks()
            if now - last_frame_time >= frame_delay_ms:
                frame_index = (frame_index + 1) % len(start_bg_frames)
                last_frame_time = now

        if start_bg_frames:
            screen.blit(start_bg_frames[frame_index], (0, 0))
        elif background_img:
            screen.blit(background_img, (0, 0))
        else:
            screen.fill(WHITE)

        for button in buttons:
            button.draw(screen)

        pygame.display.flip()
        menu_clock.tick(MENU_FPS)
        pygame.event.pump()

def game_over_screen(score):
    pygame.mixer.music.stop()
    if game_over_sound:
        game_over_sound.play()

    if game_over_img:
        screen.blit(game_over_img, (0, 0))
    else:
        screen.fill(WHITE)

    if gameover_text_img:
        text_rect = gameover_text_img.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 4 + 20))
        screen.blit(gameover_text_img, text_rect)
        score_y = text_rect.bottom + 40
    else:
        display_text("GAME OVER", font_large, RED if not game_over_img else WHITE,
                     SCREEN_WIDTH // 2, SCREEN_HEIGHT // 4, bg_box=True)
        score_y = SCREEN_HEIGHT // 2

    score_surface = font_score.render(str(score), True, (255, 215, 0) if game_over_img else BLACK)  # gold on dark bg
    score_rect = score_surface.get_rect(center=(SCREEN_WIDTH // 2, score_y))
    pad = 10
    score_bg = pygame.Rect(score_rect.left - pad, score_rect.top - pad,
                           score_rect.width + pad * 2, score_rect.height + pad * 2)
    draw_rounded_rect_alpha(screen, (0, 0, 0, 180), score_bg, radius=12)
    screen.blit(score_surface, score_rect)


    inst_y = score_rect.bottom + 50
    display_text("Press R to play again, Q to quit", font_small,
                 WHITE if game_over_img else BLACK,
                 SCREEN_WIDTH // 2, inst_y, bg_box=True)

    pygame.display.update()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return True
                elif event.key == pygame.K_q:
                    return False
        clock.tick(FPS)

def game_loop():
    global score, lives, smoothed_norm_x, cap
    smoothed_norm_x = 0.5
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    if bgm_loaded and not pygame.mixer.music.get_busy():
        pygame.mixer.music.play(-1)

    basket = Basket()
    current_speed = initial_fruit_speed
    orange = Orange(current_speed)
    score = 0
    lives = 3
    running = True

    while running:
        if background_img:
            screen.blit(background_img, (0, 0))
        else:
            screen.fill(WHITE)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

        norm_x, nose_x, nose_y, frame = get_face_and_nose()
        if norm_x is not None:
            basket.move_to(norm_x)

        if frame is not None:
            small_frame = cv2.resize(frame, (PREVIEW_W, PREVIEW_H))
            small_frame_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(np.transpose(small_frame_rgb, (1, 0, 2)))

            preview_x = SCREEN_WIDTH - PREVIEW_W - 10
            preview_y = 10

            panel_pad = 4
            label_h = 18
            panel_rect = pygame.Rect(
                preview_x - panel_pad,
                preview_y - panel_pad,
                PREVIEW_W + panel_pad * 2,
                PREVIEW_H + panel_pad * 2 + label_h
            )
            draw_rounded_rect_alpha(screen, (0, 0, 0, 170), panel_rect, radius=8)

            screen.blit(preview_surface, (preview_x, preview_y))

            if nose_x is not None and nose_y is not None:
                h, w = frame.shape[:2]
                preview_nose_x = int(nose_x * (PREVIEW_W / w))
                preview_nose_y = int(nose_y * (PREVIEW_H / h))
                if point_img:
                    draw_x = preview_x + preview_nose_x - point_w // 2
                    draw_y = preview_y + preview_nose_y - point_h // 2
                    screen.blit(point_img, (draw_x, draw_y))
                else:
                    pygame.draw.circle(screen, RED,
                                       (preview_x + preview_nose_x, preview_y + preview_nose_y),
                                       point_w // 2)

            pygame.draw.rect(screen, (255, 255, 255),
                             (preview_x - 1, preview_y - 1, PREVIEW_W + 2, PREVIEW_H + 2), 1)
            pygame.draw.rect(screen, (40, 40, 40),
                             (preview_x - 2, preview_y - 2, PREVIEW_W + 4, PREVIEW_H + 4), 1)

            cam_label = font_small.render("CAM", True, (200, 200, 200))
            cam_x = preview_x + PREVIEW_W // 2 - cam_label.get_width() // 2
            cam_y = preview_y + PREVIEW_H + 4
            screen.blit(cam_label, (cam_x, cam_y))

        orange.fall()
        if orange.get_rect().colliderect(basket.get_rect()):
            score += 1
            if catch_sound:
                catch_sound.play()
            if score % 5 == 0:
                current_speed += 0.5
            orange = Orange(current_speed)
        if orange.off_screen():
            lives -= 1
            if lives <= 0:
                running = False
            else:
                orange = Orange(current_speed)

        basket.draw()
        orange.draw()

        display_text(f"Score: {score}", font_small, WHITE, 8, 8, center=False, margin=5, bg_box=True)
        display_text(f"Lives: {lives}", font_small, (255, 80, 80), 0, 8,
                     center=False, right_align=True, margin=8, bg_box=True)

        pygame.display.update()
        clock.tick(FPS)

    cap.release()
    cv2.destroyAllWindows()
    restart = game_over_screen(score)
    if restart:
        game_loop()
    else:
        show_menu()

def main():
    show_menu()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()